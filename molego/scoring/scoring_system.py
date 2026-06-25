"""
MolecularScoringSystem: 分子评分系统。
每一步 chemical action 与碎片词汇添加后完成快速轻量化评分。
"""

from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn

from ..core.molecular_state import MolecularState


class QEDCalculator:
    """QED（药物相似性）计算。"""

    @staticmethod
    def calculate(smiles: str) -> float:
        """简化 QED 评分。"""
        try:
            from rdkit import Chem
            from rdkit.Chem import QED
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return 0.0
            return QED.qed(mol)
        except ImportError:
            # 简化估算
            return 0.5


class SACalculator:
    """SA Score（合成可及性）计算。

    使用 RDKit sascorer（基于分子复杂度和合成步骤数），
    原始范围 ~1(容易)–10(难)，归一化到 0–1（越高越容易合成）。
    """

    @staticmethod
    def calculate(smiles: str) -> float:
        """SA 评分（0-1，越高越容易合成）。"""
        try:
            from rdkit import Chem
            from rdkit.Chem import rdMolDescriptors
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return 0.0
            # SA score: 1 (easy) to 10 (difficult)
            raw = rdMolDescriptors.BertzCT(mol)  # complexity metric
            try:
                from rdkit.Contrib.SA_Score import sascorer
                sa_raw = sascorer.calculateScore(mol)
                # Normalize: 1→1.0, 10→0.0
                return max(0.0, min(1.0, (10.0 - sa_raw) / 9.0))
            except ImportError:
                # Fallback: heuristic based on Bertz complexity
                # Typical drug molecules: CT 200-800
                return max(0.0, min(1.0, 1.0 - raw / 1500.0))
        except Exception:
            return 0.5


class InteractionSatisfactionScorer(nn.Module):
    """相互作用满足度评分网络。"""

    def __init__(self, hidden_dim: int = 512):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        molecule_features: torch.Tensor,
        pocket_embedding: torch.Tensor,
        interaction_stats: torch.Tensor,
    ) -> torch.Tensor:
        combined = torch.cat([
            molecule_features, pocket_embedding, interaction_stats
        ], dim=-1)
        return self.scorer(combined).squeeze(-1)


class MolecularScoringSystem(nn.Module):
    """
    分子评分系统。
    加权多目标评分，引导规划路径向"相互作用满足度高、结构稳定、结合模式多样"方向演进。
    """

    def __init__(self, hidden_dim: int = 512):
        super().__init__()
        self.interaction_scorer = InteractionSatisfactionScorer(hidden_dim)

        # 可学习的维度权重
        self.dimension_weights = nn.Parameter(torch.ones(8) / 8)

    def forward(
        self,
        state: MolecularState,
        molecule_features: Optional[torch.Tensor] = None,
        pocket_embedding: Optional[torch.Tensor] = None,
    ) -> dict[str, float]:
        """
        计算分子综合评分。

        Returns:
            dict 包含各维度评分和综合评分。
        """
        scores = {}

        # QED（从 SMILES 计算，如可用）
        smiles = state.to_smiles()
        if smiles and state.qed == 0.0:
            scores["qed"] = QEDCalculator.calculate(smiles)
            state.qed = scores["qed"]
        else:
            scores["qed"] = state.qed

        # SA（从 SMILES 计算，如可用）
        if smiles and state.sa_score == 0.0:
            scores["sa_score"] = SACalculator.calculate(smiles)
            state.sa_score = scores["sa_score"]
        else:
            scores["sa_score"] = state.sa_score

        # 空间碰撞惩罚
        scores["steric_penalty"] = 0.0
        if "Clash" in str(state.constraint_violations):
            scores["steric_penalty"] = -0.5

        # 口袋占用率
        scores["pocket_occupancy"] = state.interaction_coverage

        # 相互作用满足度（神经网络评分，如输入可用）
        if molecule_features is not None and pocket_embedding is not None:
            interaction_stats = torch.tensor([[
                state.hydrogen_bond_diversity,
                state.interaction_coverage,
                state.conformational_energy,
                state.strain_energy,
            ]], device=molecule_features.device)
            nn_score = self.interaction_scorer(
                molecule_features.unsqueeze(0) if molecule_features.dim() == 1 else molecule_features,
                pocket_embedding.unsqueeze(0) if pocket_embedding.dim() == 1 else pocket_embedding,
                interaction_stats,
            )
            scores["interaction_satisfaction"] = nn_score.item()
        else:
            scores["interaction_satisfaction"] = state.interaction_completion_score

        # 亲和力预测
        scores["predicted_affinity"] = state.predicted_affinity

        # 构象能量惩罚
        scores["conf_energy_penalty"] = max(0, state.conformational_energy - 50) * 0.01

        # 应变能惩罚
        scores["strain_penalty"] = max(0, state.strain_energy - 30) * 0.01

        # 氢键多样性
        scores["hbond_diversity"] = state.hydrogen_bond_diversity

        # 多样性
        scores["diversity"] = state.diversity_score

        # 加权综合
        weights = torch.softmax(self.dimension_weights, dim=0).detach().cpu().numpy()
        composite = (
            weights[0] * scores["interaction_satisfaction"]
            + weights[1] * scores["qed"]
            + weights[2] * scores["sa_score"]
            + weights[3] * scores["pocket_occupancy"]
            + weights[4] * scores["hbond_diversity"]
            + weights[5] * scores["diversity"]
            - weights[6] * scores["conf_energy_penalty"]
            - weights[7] * scores["strain_penalty"]
        )

        scores["composite"] = composite
        return scores
