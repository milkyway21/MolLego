"""
ChemicalActionSystem: 化学操作系统。
统一接口管理 chemical action 的预测、验证与执行。
"""

from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn

from ..core.fragment_token import ChemicalAction


# 化学操作 → 碎片名称映射（名称与 fragment_database.py 中的 token name 对齐）
ACTION_TO_FRAGMENT_TYPES: dict[ChemicalAction, list[str]] = {
    ChemicalAction.ADD_DONOR: [
        "hbd_hydroxyl", "hbd_primary_amino", "hbd_secondary_amino",
        "hbd_amide_nh", "hbd_sulfonamide_nh", "hbd_urea_nh",
        "hbd_guanidine", "hbd_carboxylic_acid_oh", "hbd_thiol",
        "hbd_tetrazole_nh", "hbd_pyrazole_nh", "hbd_imidazole_nh",
    ],
    ChemicalAction.ADD_ACCEPTOR: [
        "hba_carbonyl", "hba_ether_oxygen", "hba_sulfonyl", "hba_nitro",
        "hba_pyridine_n", "hba_pyrimidine_n", "hba_imidazole_n",
        "hba_thiazole_n", "hba_morpholine_o", "hba_phosphoryl", "hba_carboxylate",
    ],
    ChemicalAction.EXTEND_LINKER: [
        "linker_ethylene", "linker_propylene", "linker_amide",
        "linker_sulfonamide", "linker_ether", "linker_ester",
        "linker_urea", "linker_carbamate", "linker_triazole",
        "linker_piperazine", "linker_piperidine", "linker_methylenedioxy",
    ],
    ChemicalAction.CLOSE_RING: [
        "ring_cyclohexane", "ring_cyclopentane", "ring_piperidine",
        "ring_piperazine", "ring_morpholine", "ring_pyrrolidine",
        "ring_azetidine", "ring_oxetane", "ring_thiomorpholine", "ring_azepane",
        "spiro_cyclopropane", "spiro_cyclobutane", "spiro_oxetane", "spiro_azetidine",
    ],
    ChemicalAction.ADD_AROMATIC: [
        "aryl_phenyl", "aryl_pyridine_2", "aryl_pyridine_3", "aryl_pyrimidine",
        "aryl_pyridazine", "aryl_pyrazine", "aryl_triazine",
        "aryl_thiophene", "aryl_furan", "aryl_pyrrole", "aryl_imidazole",
        "aryl_pyrazole", "aryl_thiazole", "aryl_oxazole", "aryl_isoxazole",
        "aryl_tetrazole", "aryl_purine", "aryl_quinazoline",
    ],
    ChemicalAction.FORM_AMIDE: [
        "polar_amide", "polar_sulfonamide", "polar_sulfonamide_2",
        "polar_urea", "polar_carbamate", "polar_thiourea",
    ],
    ChemicalAction.ADD_HYDROPHOBIC: [
        "hydro_methyl", "hydro_ethyl", "hydro_isopropyl", "hydro_tert_butyl",
        "hydro_cyclohexyl", "hydro_cyclopentyl", "hydro_n_propyl",
        "hydro_n_butyl", "hydro_neopentyl", "hydro_adamantyl",
    ],
    ChemicalAction.BRANCH: [
        "hydro_isopropyl", "hydro_tert_butyl", "hydro_neopentyl",
    ],
    ChemicalAction.REPLACE_ATOM: [
        "aryl_pyridine_2", "aryl_pyrimidine", "aryl_thiophene", "aryl_furan",
    ],
    ChemicalAction.ADD_PI_STACKING: [
        "aryl_phenyl", "fused_naphthalene", "aryl_pyridine_2",
        "fused_indole", "fused_quinoline",
    ],
    ChemicalAction.ADD_IONIC: [
        "pharm_carboxylate", "pharm_guanidinium", "pharm_ammonium",
        "pharm_tetrazolate", "pharm_sulfonate",
    ],
    ChemicalAction.FUSE_RING: [
        "fused_naphthalene", "fused_indole", "fused_quinoline",
        "fused_isoquinoline", "fused_quinazoline", "fused_quinoxaline",
        "fused_benzimidazole", "fused_benzoxazole", "fused_benzothiazole",
        "fused_purine", "fused_indazole",
    ],
    ChemicalAction.SPIRO_CONNECT: [
        "spiro_cyclopropane", "spiro_cyclobutane", "spiro_oxetane",
        "spiro_azetidine", "spiro_piperidine_4_oxetane", "spiro_pyrrolidine_3_oxetane",
    ],
    ChemicalAction.TERMINATE: [],
}


class ChemicalActionPredictor(nn.Module):
    """化学操作预测网络（SwiGLU 解码器）。"""

    def __init__(
        self,
        hidden_dim: int = 512,
        num_actions: int = len(ChemicalAction),
        num_layers: int = 4,
        num_heads: int = 8,
    ):
        super().__init__()

        # Lazy import to avoid circular dependency
        from .fragment_generator import SwiGLUTransformerDecoderLayer

        # SwiGLU 解码器层（与碎片生成器一致）
        self.layers = nn.ModuleList([
            SwiGLUTransformerDecoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=0.1,
                batch_first=True,
            )
            for _ in range(num_layers)
        ])

        # 化学操作预测头
        self.action_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_actions),
        )

        # 前一步化学操作嵌入
        self.prev_action_embedding = nn.Embedding(num_actions, hidden_dim)

    def forward(
        self,
        memory: torch.Tensor,              # (B, S, H) 来自 SE(3) 编码器
        prev_action_ids: torch.Tensor,      # (B,) 前一步操作 ID
        tgt: torch.Tensor,                  # (B, T, H) 当前解码状态
        tgt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Returns:
            action_logits: (B, T, num_actions)
        """
        # 融合前一步操作信息
        prev_emb = self.prev_action_embedding(prev_action_ids)  # (B, H)
        x = tgt + prev_emb.unsqueeze(1)

        # SwiGLU 解码
        for layer in self.layers:
            x = layer(x, memory, tgt_mask=tgt_mask)

        # 预测
        action_logits = self.action_head(x)
        return action_logits


class ChemicalActionSystem:
    """化学操作系统 — 管理 action 的预测、验证与执行。"""

    def __init__(self):
        self.action_names = [a.value for a in ChemicalAction]
        self.action_to_fragments = ACTION_TO_FRAGMENT_TYPES

    def validate_action(
        self,
        action: ChemicalAction,
        current_smiles: str,
        available_attachment_points: int,
    ) -> bool:
        """验证化学操作是否可执行。"""
        if action == ChemicalAction.TERMINATE:
            return True
        if available_attachment_points <= 0:
            return False
        if action == ChemicalAction.CLOSE_RING and len(current_smiles) < 5:
            return False
        return True

    def get_compatible_fragments(self, action: ChemicalAction) -> list[str]:
        """获取与化学操作兼容的碎片类型。"""
        return self.action_to_fragments.get(action, [])

    def execute_action(
        self,
        action: ChemicalAction,
        fragment_name: str,
    ) -> dict:
        """
        执行化学操作（符号化）。
        返回操作描述，实际 SMILES 拼接由 FragmentVocabulary 完成。
        """
        return {
            "action": action.value,
            "fragment": fragment_name,
            "compatible_fragments": self.get_compatible_fragments(action),
        }
