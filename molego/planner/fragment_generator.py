"""
LanguageGuidedFragmentGenerator: 语言引导碎片自回归生成器（AR 模块）。
作为 Molecular Planner 的核心离散决策组件。
"""

from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .chemical_action import ChemicalActionPredictor
from ..core.fragment_token import ChemicalAction


class FragmentSelector(nn.Module):
    """碎片选择网络 — 基于化学操作和口袋嵌入选择最佳碎片。"""

    def __init__(
        self,
        hidden_dim: int = 512,
        vocab_size: int = 200,
    ):
        super().__init__()
        self.selection_net = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 64, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, vocab_size),
        )
        self.action_embedding = nn.Embedding(len(ChemicalAction), 64)

    def forward(
        self,
        context: torch.Tensor,        # (B, H) 当前上下文
        pocket_embedding: torch.Tensor, # (B, H) 口袋嵌入
        action_ids: torch.Tensor,       # (B,) 化学操作 ID
    ) -> torch.Tensor:
        action_emb = self.action_embedding(action_ids)
        combined = torch.cat([context, pocket_embedding, action_emb], dim=-1)
        return self.selection_net(combined)  # (B, vocab_size)


class AttachmentPredictor(nn.Module):
    """连接位点预测网络。"""

    def __init__(self, hidden_dim: int = 512):
        super().__init__()
        self.site_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.bond_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 4),  # single, double, triple, aromatic
        )

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        site_logits = self.site_head(features).squeeze(-1)
        bond_logits = self.bond_head(features)
        return site_logits, bond_logits


class GeometryPredictor(nn.Module):
    """SE(3) 几何预测网络 — 输出初始 3D 构象。"""

    def __init__(self, hidden_dim: int = 512, max_atoms: int = 30):
        super().__init__()
        self.max_atoms = max_atoms
        self.coord_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, max_atoms * 3),
        )
        self.torsion_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, max_atoms),
        )
        self.energy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 2),  # conf_energy, strain_energy
        )

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        coords = self.coord_head(features).reshape(-1, self.max_atoms, 3)
        torsions = self.torsion_head(features)
        energy = self.energy_head(features)
        return {
            "predicted_coords": coords,
            "torsion_predictions": torsions,
            "predicted_conf_energy": energy[:, 0],
            "predicted_strain_energy": energy[:, 1],
        }


class InteractionScorePredictor(nn.Module):
    """交互改善分数预测。"""

    def __init__(self, hidden_dim: int = 512):
        super().__init__()
        self.score_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.score_net(features).squeeze(-1)


class SwiGLU(nn.Module):
    """SwiGLU 激活: SiLU(x @ W_gate) * (x @ W_up)。"""

    def forward(self, x_gate: torch.Tensor, x_up: torch.Tensor) -> torch.Tensor:
        return F.silu(x_gate) * x_up


class SwiGLUFeedForward(nn.Module):
    """SwiGLU FFN: x → (SiLU(x·W_gate) ⊙ x·W_up) · W_down。"""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class SwiGLUTransformerDecoderLayer(nn.Module):
    """
    Transformer Decoder Layer with SwiGLU FFN。
    Pre-Norm 架构 + SwiGLU，其余接口与 nn.TransformerDecoderLayer 兼容。
    """

    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        batch_first: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.batch_first = batch_first

        # 兼容 nn.TransformerDecoder 所需的 self_attn.batch_first 属性
        self.self_attn = type("_CompatAttn", (), {"batch_first": True})()

        # Self-attention (causal)
        self.self_attn_q = nn.Linear(d_model, d_model)
        self.self_attn_k = nn.Linear(d_model, d_model)
        self.self_attn_v = nn.Linear(d_model, d_model)
        self.self_attn_out = nn.Linear(d_model, d_model)

        # Cross-attention (memory)
        self.cross_attn_q = nn.Linear(d_model, d_model)
        self.cross_attn_k = nn.Linear(d_model, d_model)
        self.cross_attn_v = nn.Linear(d_model, d_model)
        self.cross_attn_out = nn.Linear(d_model, d_model)

        # SwiGLU FFN
        self.ffn = SwiGLUFeedForward(d_model, dim_feedforward, dropout)

        # Pre-Norm
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def _multi_head_attn(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out_proj: nn.Linear,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, _ = q.shape
        M = k.shape[1]
        H, D = self.nhead, self.head_dim

        q = q.view(B, N, H, D).transpose(1, 2)  # (B, H, N, D)
        k = k.view(B, M, H, D).transpose(1, 2)  # (B, H, M, D)
        v = v.view(B, M, H, D).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) / (D ** 0.5)

        if attn_mask is not None:
            attn = attn + attn_mask.to(q.dtype)
        if key_padding_mask is not None:
            attn = attn.masked_fill(key_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf"))

        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, N, -1)
        return out_proj(out)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        # 1. Pre-Norm + Causal Self-Attention + Residual
        x = tgt
        x_norm = self.norm1(x)
        attn_out = self._multi_head_attn(
            self.self_attn_q(x_norm),
            self.self_attn_k(x_norm),
            self.self_attn_v(x_norm),
            self.self_attn_out,
            attn_mask=tgt_mask,
            key_padding_mask=tgt_key_padding_mask,
        )
        x = x + self.dropout(attn_out)

        # 2. Pre-Norm + Cross-Attention + Residual
        x_norm = self.norm2(x)
        cross_out = self._multi_head_attn(
            self.cross_attn_q(x_norm),
            self.cross_attn_k(memory),
            self.cross_attn_v(memory),
            self.cross_attn_out,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
        )
        x = x + self.dropout(cross_out)

        # 3. Pre-Norm + SwiGLU FFN + Residual
        x = x + self.ffn(self.norm3(x))

        return x


class LanguageGuidedFragmentGenerator(nn.Module):
    """
    语言引导碎片自回归生成器（AR 模块）。
    对应分阶段训练第二阶段的核心模块。

    核心功能：基于相互作用规划目标，预测 chemical action 与对应碎片序列。
    """

    def __init__(
        self,
        hidden_dim: int = 512,
        vocab_size: int = 200,
        num_layers: int = 6,
        num_heads: int = 8,
        max_atoms: int = 30,
        num_hotspot_types: int = 4,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        # 序列编码
        self.seq_embedding = nn.Embedding(vocab_size, hidden_dim)
        self.pos_encoding = nn.Embedding(512, hidden_dim)

        # Transformer 解码器 (SwiGLU + Pre-Norm)
        # SwiGLU FFN 维度: 2/3 * 4 * d_model ≈ 1365, 取整为 1360 保持参数量相近
        swiglu_ffn_dim = int(hidden_dim * 4 * 2 / 3)
        # 对齐到 64 的倍数（GPU 友好）
        swiglu_ffn_dim = (swiglu_ffn_dim + 63) // 64 * 64

        decoder_layer = SwiGLUTransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=swiglu_ffn_dim,
            dropout=0.1,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        # 子模块
        self.action_predictor = ChemicalActionPredictor(hidden_dim)
        self.fragment_selector = FragmentSelector(hidden_dim, vocab_size)
        self.attachment_predictor = AttachmentPredictor(hidden_dim)
        self.geometry_predictor = GeometryPredictor(hidden_dim, max_atoms)
        self.interaction_score_predictor = InteractionScorePredictor(hidden_dim)

        # 条件投影（将 3 维条件向量投影到 hidden_dim）
        self.cond_proj = nn.Linear(3, hidden_dim)

        # 热点类型数量由配置决定；旧模型默认 4，Stage-1 完整协议使用 8。
        self.hotspot_type_embedding = nn.Embedding(num_hotspot_types, hidden_dim)

        # 温度参数
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(
        self,
        memory: torch.Tensor,                   # (B, S, H) 来自世界模型
        seq_tokens: torch.Tensor,                # (B, T) 当前序列 token ID
        hotspot_type: torch.Tensor,              # (B,) 热点类型
        hotspot_intensity: torch.Tensor,         # (B,) 热点强度
        current_conf_energy: torch.Tensor,       # (B,) 当前构象能量
        current_interaction_score: torch.Tensor, # (B,) 当前交互分数
        prev_action_ids: torch.Tensor,           # (B,) 前一步操作 ID
        random_temperature: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        B, T = seq_tokens.shape

        # 序列嵌入
        positions = torch.arange(T, device=seq_tokens.device)
        seq_emb = self.seq_embedding(seq_tokens) + self.pos_encoding(positions)

        # 添加额外条件（投影到 hidden_dim）
        cond = torch.stack([
            hotspot_intensity, current_conf_energy,
            current_interaction_score
        ], dim=-1)  # (B, 3)
        cond_emb = self.cond_proj(cond).unsqueeze(1).expand(-1, T, -1)  # (B, T, H)

        # 热点类型嵌入
        hotspot_emb = self.hotspot_type_embedding(hotspot_type)  # (B, H)
        hotspot_emb = hotspot_emb.unsqueeze(1).expand(-1, T, -1)  # (B, T, H)

        seq_emb = seq_emb + cond_emb + hotspot_emb

        # 自回归解码
        causal_mask = torch.triu(
            torch.ones(T, T, device=seq_tokens.device), diagonal=1
        ).bool()
        decoded = self.decoder(seq_emb, memory, tgt_mask=causal_mask)

        # 所有时间步的输出
        last_hidden = decoded[:, -1, :]  # (B, H)

        # 预测
        action_logits = self.action_predictor(memory, prev_action_ids, decoded)

        # FragmentSelector: 对每个时间步分别预测
        # decoded: (B, T, H) → 对每个 t 取 decoded[:, t, :] 做选择
        pocket_emb = memory.mean(dim=1)  # (B, H)
        fragment_logits_list = []
        for t in range(T):
            frag_t = self.fragment_selector(decoded[:, t, :], pocket_emb, prev_action_ids)
            fragment_logits_list.append(frag_t)
        fragment_logits = torch.stack(fragment_logits_list, dim=1)  # (B, T, vocab_size)

        site_logits, bond_logits = self.attachment_predictor(last_hidden)
        geometry_out = self.geometry_predictor(last_hidden)
        interaction_improvement = self.interaction_score_predictor(last_hidden)

        # 应用温度和 Top-p 采样
        if random_temperature != 1.0:
            fragment_logits = fragment_logits / random_temperature

        result = {
            "action_logits": action_logits,
            "fragment_logits": fragment_logits,
            "attachment_site_logits": site_logits,
            "bond_type_logits": bond_logits,
            **geometry_out,
            "interaction_improvement_score": interaction_improvement,
            "decoded_features": decoded,
        }
        # Stable training aliases. Keep the original inference keys for
        # backward compatibility while exposing the names used by Trainer.
        result["geometry_pred"] = result["predicted_coords"]
        result["torsion_pred"] = result["torsion_predictions"]
        result["energy_pred"] = result["predicted_conf_energy"]
        result["interaction_improvement_pred"] = result[
            "interaction_improvement_score"
        ]
        return result

    @torch.no_grad()
    def generate_step(
        self,
        memory: torch.Tensor,
        current_seq: list[int],
        prev_action_id: int,
        hotspot_type: int = 0,
        hotspot_intensity: float = 0.5,
        current_energy: float = 0.0,
        current_score: float = 0.0,
        temperature: float = 1.0,
        top_p: float = 0.9,
        top_k: int = 50,
    ) -> dict:
        """单步生成（推理用）。"""
        device = memory.device
        seq_tensor = torch.tensor([current_seq], device=device)
        prev_action = torch.tensor([prev_action_id], device=device)
        h_type = torch.tensor([hotspot_type], device=device)
        h_intensity = torch.tensor([hotspot_intensity], device=device)
        c_energy = torch.tensor([current_energy], device=device)
        c_score = torch.tensor([current_score], device=device)

        out = self.forward(
            memory, seq_tensor, h_type, h_intensity,
            c_energy, c_score, prev_action, temperature,
        )

        # Top-p / Top-k 采样碎片
        frag_logits = out["fragment_logits"][0, -1] / temperature
        probs = F.softmax(frag_logits, dim=-1)

        sorted_probs, sorted_idx = probs.sort(descending=True)
        cumsum = sorted_probs.cumsum(dim=0)
        mask = cumsum <= top_p
        mask[0] = True
        top_probs = sorted_probs[mask][:top_k]
        top_ids = sorted_idx[mask][:top_k]
        top_probs = top_probs / top_probs.sum()

        sampled_idx = torch.multinomial(top_probs, 1).item()
        fragment_id = top_ids[sampled_idx].item()

        # 化学操作
        action_probs = F.softmax(out["action_logits"][0, -1], dim=-1)
        action_id = torch.argmax(action_probs).item()

        # 标记环融合操作
        from ..core.fragment_token import ChemicalAction
        action = list(ChemicalAction)[action_id] if action_id < len(ChemicalAction) else ChemicalAction.TERMINATE
        ring_fusion_type = None
        if action == ChemicalAction.FUSE_RING:
            ring_fusion_type = "ortho"
        elif action == ChemicalAction.SPIRO_CONNECT:
            ring_fusion_type = "spiro"

        return {
            "action_id": action_id,
            "fragment_id": fragment_id,
            "ring_fusion_type": ring_fusion_type,
            "fragment_prob": top_probs[sampled_idx].item(),
            "predicted_coords": out["predicted_coords"][0].detach(),
            "predicted_conf_energy": out["predicted_conf_energy"][0].item(),
            "predicted_strain_energy": out["predicted_strain_energy"][0].item(),
            "interaction_improvement": out["interaction_improvement_score"][0].item(),
        }
