"""
InteractionWorldModel: 相互作用世界模型（第一层）。
统一入口，整合 SE3PocketEncoder + InteractionFieldAnalyzer + MultiHotspotExplorationEngine。
"""

from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn

from .pocket_encoder import SE3PocketEncoder
from .interaction_analyzer import InteractionFieldAnalyzer
from .hotspot_engine import MultiHotspotExplorationEngine
from ..core.interaction_field import InteractionField


class InteractionWorldModel(nn.Module):
    """
    相互作用世界模型 — MoLego 第一层。
    对应分阶段训练第一阶段的 Interaction Foundation Model。
    学习蛋白-配体相互作用场（interaction field）与空间物理规律。
    """

    def __init__(
        self,
        num_atom_types: int = 100,
        hidden_dim: int = 512,
        num_layers: int = 8,
        num_heads: int = 8,
        top_n_hotspots: int = 10,
        num_fragment_types: int = 50,
        max_atoms: int = 512,
    ):
        super().__init__()

        self.pocket_encoder = SE3PocketEncoder(
            num_atom_types=num_atom_types,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            max_atoms=max_atoms,
        )

        self.interaction_analyzer = InteractionFieldAnalyzer(
            hidden_dim=hidden_dim,
        )

        self.hotspot_engine = MultiHotspotExplorationEngine(
            hidden_dim=hidden_dim,
            top_n=top_n_hotspots,
            num_fragment_types=num_fragment_types,
        )

    def forward(
        self,
        atom_types: torch.Tensor,
        coords: torch.Tensor,
        features: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """
        完整前向传播。

        Returns:
            dict 包含:
            - pocket_embedding: (B, H)
            - interaction_field: (B, N, H)
            - hotspot_scores: (B, N, 4)
            - intensity: (B, N)
            - interaction_types: (B, N, 7)
            - top_hotspot_indices: (B, top_n)
            - top_hotspot_features: (B, top_n, H)
            - top_hotspot_coords: (B, top_n, 3)
        """
        # Step 1: SE(3) 编码
        encoder_out = self.pocket_encoder(atom_types, coords, features, mask)

        # Step 2: 相互作用场分析
        analysis_out = self.interaction_analyzer(
            encoder_out["node_features"],
            encoder_out["hotspot_scores"],
            mask,
        )

        # Step 3: 多热点探索
        hotspot_out = self.hotspot_engine(
            encoder_out["node_features"],
            encoder_out["coords"],
            mask=mask,
        )

        return {
            **encoder_out,
            **analysis_out,
            "top_hotspot_indices": hotspot_out["hotspot_indices"],
            "top_hotspot_features": hotspot_out["hotspot_features"],
            "top_hotspot_coords": hotspot_out["hotspot_coords"],
            "hotspot_embeddings": hotspot_out["hotspot_embeddings"],
        }

    def get_interaction_field(
        self,
        atom_types: torch.Tensor,
        coords: torch.Tensor,
        features: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        batch_idx: int = 0,
    ) -> InteractionField:
        """获取单个样本的相互作用场对象。"""
        out = self.forward(atom_types, coords, features, mask)
        return self.interaction_analyzer.build_interaction_field(
            out, out["coords"], batch_idx
        )
