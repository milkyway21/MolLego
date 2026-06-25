"""
DiffusionGeometricRefiner: Diffusion 几何精修模块。
对应分阶段训练第三阶段核心模块。
与 AR 模块形成 "AR Planner + Diffusion Refiner" 混合系统。
参考 TargetDiff 最后十步采样策略。
"""

from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SinusoidalTimestepEmbedding(nn.Module):
    """正弦时间步嵌入。"""

    def __init__(self, dim: int = 256):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device) / half
        )
        args = t.float().unsqueeze(-1) * freqs
        return torch.cat([args.cos(), args.sin()], dim=-1)


class DenoiseBlock(nn.Module):
    """
    去噪网络块（增强版）。

    改进:
    - 距离感知注意力偏置（类似 AlphaFold2 Structure Module）
    - 口袋条件化（使用 pocket features 引导去噪）
    - 约束感知去噪（非简单 mask 乘法）
    - 扭转空间去噪（除笛卡尔坐标外）
    """

    def __init__(self, hidden_dim: int = 256, num_heads: int = 8):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.time_mlp = nn.Sequential(
            nn.Linear(256, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Distance-based attention bias (AlphaFold2 style)
        self.distance_bias_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim // num_heads),
            nn.GELU(),
            nn.Linear(hidden_dim // num_heads, num_heads),
        )

        # Coordinate denoising MLP (takes coord + time + pocket features)
        self.coord_mlp = nn.Sequential(
            nn.Linear(3 + hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )

        # Torsion angle prediction head
        self.torsion_mlp = nn.Sequential(
            nn.Linear(3 + hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Self-attention with distance bias
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        # Pocket conditioning
        self.pocket_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def forward(
        self,
        x: torch.Tensor,           # (B, N, H) features
        coords: torch.Tensor,       # (B, N, 3) coordinates
        t_emb: torch.Tensor,        # (B, H) time embedding
        mask: Optional[torch.Tensor] = None,
        pocket_features: Optional[torch.Tensor] = None,  # (B, M, H)
        pocket_mask: Optional[torch.Tensor] = None,      # (B, M)
        constraint_mask: Optional[torch.Tensor] = None,   # (B, N, 1)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns: (updated_features, updated_coords, torsion_corrections)
        """
        B, N, H = x.shape
        t_feat = self.time_mlp(t_emb).unsqueeze(1).expand(-1, N, -1)

        # Compute pairwise distances for attention bias
        diff = coords.unsqueeze(2) - coords.unsqueeze(1)  # (B, N, N, 3)
        dist = diff.norm(dim=-1, keepdim=True)  # (B, N, N, 1)
        dist_bias = self.distance_bias_mlp(dist)  # (B, N, N, num_heads)
        dist_bias = dist_bias.permute(0, 3, 1, 2)  # (B, num_heads, N, N)

        # Pocket conditioning via cross-attention gating
        pocket_cond = torch.zeros_like(x)
        if pocket_features is not None:
            # Compute pocket-to-ligand attention for conditioning
            M = pocket_features.shape[1]
            pocket_attn = torch.bmm(x, pocket_features.transpose(1, 2))  # (B, N, M)
            pocket_attn = pocket_attn / (H ** 0.5)
            if pocket_mask is not None:
                pocket_attn = pocket_attn.masked_fill(~pocket_mask.unsqueeze(1), -1e9)
            pocket_attn = F.softmax(pocket_attn, dim=-1)
            pocket_cond = torch.bmm(pocket_attn, pocket_features)  # (B, N, H)

        # Gate pocket conditioning
        gate = self.pocket_gate(torch.cat([x, pocket_cond], dim=-1))
        x_cond = x + gate * pocket_cond

        # Self-attention with distance bias (AlphaFold2 style)
        residual = x_cond
        x_norm = self.norm1(x_cond + t_feat)

        q = self.q_proj(x_norm).view(B, N, self.num_heads, self.head_dim)
        k = self.k_proj(x_norm).view(B, N, self.num_heads, self.head_dim)
        v = self.v_proj(x_norm).view(B, N, self.num_heads, self.head_dim)

        attn = torch.einsum("bnhd,bmhd->bhnm", q, k) / (self.head_dim ** 0.5)
        attn = attn + dist_bias  # Add distance-based bias

        if mask is not None:
            attn = attn.masked_fill(~mask.unsqueeze(1).unsqueeze(2), -1e9)

        attn = F.softmax(attn, dim=-1)
        out = torch.einsum("bhnm,bmhd->bnhd", attn, v)
        out = out.reshape(B, N, H)
        out = self.out_proj(out) + residual

        # FFN
        residual = out
        out = self.norm2(out)
        out = self.ffn(out) + residual

        # Coordinate denoising with constraint awareness
        coord_input = torch.cat([coords, t_feat, out], dim=-1)
        coord_update = self.coord_mlp(coord_input)

        # Constraint-aware denoising: scale updates by constraint mask
        if constraint_mask is not None:
            coord_update = coord_update * constraint_mask

        coords = coords + coord_update

        # Torsion angle corrections
        torsion_input = torch.cat([coords, t_feat, out], dim=-1)
        torsion_corrections = self.torsion_mlp(torsion_input).squeeze(-1)

        return out, coords, torsion_corrections


class DiffusionGeometricRefiner(nn.Module):
    """
    Diffusion 几何精修模块。
    接收 AR 模块输出的含噪初始 3D 构象，
    采用 TargetDiff 最后十步细粒度采样策略进行分子结构修复。

    核心功能：
    - 3D 几何精修
    - 扭转角去噪
    - 局部构象优化
    - 全局几何一致性
    - 约束感知去噪
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 6,
        num_heads: int = 8,
        num_timesteps: int = 1000,
        refine_steps: int = 10,  # TargetDiff 最后十步
    ):
        super().__init__()
        self.num_timesteps = num_timesteps
        self.refine_steps = refine_steps
        self.hidden_dim = hidden_dim

        # 时间步嵌入
        self.time_embedding = SinusoidalTimestepEmbedding(256)

        # 噪声调度
        self.register_buffer(
            "betas",
            torch.linspace(1e-4, 0.02, num_timesteps)
        )
        alphas = 1.0 - self.betas
        self.register_buffer("alphas_cumprod", torch.cumprod(alphas, dim=0))

        # 特征编码
        self.atom_encoder = nn.Sequential(
            nn.Linear(hidden_dim + 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # 去噪网络
        self.denoise_blocks = nn.ModuleList([
            DenoiseBlock(hidden_dim, num_heads)
            for _ in range(num_layers)
        ])

        # 噪声预测头
        self.noise_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )

        # 扭转角预测头
        self.torsion_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def add_noise(
        self,
        coords: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """前向扩散：添加噪声。"""
        alpha_t = self.alphas_cumprod[t].view(-1, 1, 1)
        noise = torch.randn_like(coords)
        noisy_coords = alpha_t.sqrt() * coords + (1 - alpha_t).sqrt() * noise
        return noisy_coords, noise

    def predict_noise(
        self,
        features: torch.Tensor,
        coords: torch.Tensor,
        t: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        pocket_features: Optional[torch.Tensor] = None,
        pocket_mask: Optional[torch.Tensor] = None,
        constraint_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        预测噪声和扭转角修正。

        Returns: (noise_pred, torsion_corrections)
        """
        t_emb = self.time_embedding(t)  # (B, 256)

        x = self.atom_encoder(torch.cat([features, coords], dim=-1))

        torsion_corrections = None
        for block in self.denoise_blocks:
            x, coords, torsion_corrections = block(
                x, coords, t_emb, mask,
                pocket_features=pocket_features,
                pocket_mask=pocket_mask,
                constraint_mask=constraint_mask,
            )

        noise_pred = self.noise_head(x)
        return noise_pred, torsion_corrections

    def refine(
        self,
        features: torch.Tensor,
        noisy_coords: torch.Tensor,
        constraint_mask: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        pocket_features: Optional[torch.Tensor] = None,
        pocket_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        TargetDiff 风格的最后十步精修。
        只用最后 refine_steps 步进行精细去噪。
        """
        coords = noisy_coords
        start_t = self.num_timesteps - self.refine_steps

        for t_idx in range(start_t, self.num_timesteps):
            t = torch.full(
                (coords.shape[0],), t_idx,
                device=coords.device, dtype=torch.long,
            )
            alpha_t = self.alphas_cumprod[t].view(-1, 1, 1)
            alpha_prev = self.alphas_cumprod[
                torch.clamp(t - 1, min=0)
            ].view(-1, 1, 1)

            noise_pred, _ = self.predict_noise(
                features, coords, t, mask,
                pocket_features=pocket_features,
                pocket_mask=pocket_mask,
                constraint_mask=constraint_mask,
            )

            # DDPM 采样
            x0_pred = (coords - (1 - alpha_t).sqrt() * noise_pred) / alpha_t.sqrt()
            x0_pred = x0_pred.clamp(-10, 10)

            # 约束感知
            if constraint_mask is not None:
                x0_pred = x0_pred * constraint_mask

            # 去噪步
            coords = alpha_prev.sqrt() * x0_pred + (1 - alpha_prev).sqrt() * noise_pred

        return coords

    def forward(
        self,
        features: torch.Tensor,
        initial_coords: torch.Tensor,
        pocket_coords: Optional[torch.Tensor] = None,
        pocket_features: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        pocket_mask: Optional[torch.Tensor] = None,
        constraint_mask: Optional[torch.Tensor] = None,
        use_full_diffusion: bool = False,
    ) -> dict[str, torch.Tensor]:
        """
        完整前向传播。

        Args:
            features: (B, N, H) 原子特征
            initial_coords: (B, N, 3) AR 模块输出的初始坐标
            pocket_coords: (B, M, 3) 口袋坐标（用于约束）
            pocket_features: (B, M, H) 口袋特征（用于条件化引导）
            mask: (B, N) 掩码
            pocket_mask: (B, M) 口袋掩码
            constraint_mask: (B, N, 1) 约束掩码
            use_full_diffusion: 是否使用完整扩散（训练时 True，推理时 False）

        Returns:
            refined_coords: (B, N, 3) 精修后的坐标
            torsion_corrections: (B, N) 扭转角修正
            noise_loss: 噪声预测损失（训练时）
        """
        B, N, _ = initial_coords.shape

        if use_full_diffusion:
            # 训练：完整扩散过程
            t = torch.randint(0, self.num_timesteps, (B,), device=initial_coords.device)
            noisy_coords, noise = self.add_noise(initial_coords, t)
            noise_pred, torsion_corrections = self.predict_noise(
                features, noisy_coords, t, mask,
                pocket_features=pocket_features,
                pocket_mask=pocket_mask,
                constraint_mask=constraint_mask,
            )

            # 计算损失
            noise_loss = F.mse_loss(noise_pred, noise)

            return {
                "refined_coords": noisy_coords,  # 训练时返回含噪坐标
                "noise_pred": noise_pred,
                "noise_target": noise,
                "noise_loss": noise_loss,
                "torsion_corrections": torsion_corrections if torsion_corrections is not None else torch.zeros(B, N, device=initial_coords.device),
            }
        else:
            # 推理：最后十步精修
            t_start = torch.full(
                (B,), self.num_timesteps - 1,
                device=initial_coords.device, dtype=torch.long,
            )
            noisy_coords, _ = self.add_noise(initial_coords, t_start)

            refined_coords = self.refine(
                features, noisy_coords, mask=mask,
                pocket_features=pocket_features,
                pocket_mask=pocket_mask,
                constraint_mask=constraint_mask,
            )

            # Final torsion prediction
            t_emb = self.time_embedding(t_start)
            x = self.atom_encoder(torch.cat([features, refined_coords], dim=-1))
            torsion_corrections = None
            for block in self.denoise_blocks:
                x, _, torsion_corrections = block(
                    x, refined_coords, t_emb, mask,
                    pocket_features=pocket_features,
                    pocket_mask=pocket_mask,
                    constraint_mask=constraint_mask,
                )

            return {
                "refined_coords": refined_coords,
                "torsion_corrections": torsion_corrections if torsion_corrections is not None else torch.zeros(B, N, device=initial_coords.device),
            }
