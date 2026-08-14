"""
InteractionWorldModel: 相互作用世界模型（第一层）。
统一入口，整合 SE3PocketEncoder + InteractionFieldAnalyzer + MultiHotspotExplorationEngine。
"""

from __future__ import annotations
from collections.abc import Mapping, Sequence
from typing import Optional
import torch
import torch.nn as nn

from .pocket_encoder import SE3PocketEncoder
from .interaction_analyzer import InteractionFieldAnalyzer
from .hotspot_engine import MultiHotspotExplorationEngine
from .cavity_analyzer import CavityQueryAnalyzer
from .interaction_state import FragmentConditionedStateEvaluator
from ..data.pocket_geometry import CAVITY_INTERACTION_TYPES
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
        max_neighbors: int = 32,
        neighbor_radius: float = 8.0,
    ):
        super().__init__()

        self.pocket_encoder = SE3PocketEncoder(
            num_atom_types=num_atom_types,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            max_atoms=max_atoms,
            max_neighbors=max_neighbors,
            neighbor_radius=neighbor_radius,
        )

        self.interaction_analyzer = InteractionFieldAnalyzer(
            hidden_dim=hidden_dim,
        )

        self.hotspot_engine = MultiHotspotExplorationEngine(
            hidden_dim=hidden_dim,
            top_n=top_n_hotspots,
            num_fragment_types=num_fragment_types,
        )
        self.cavity_analyzer = CavityQueryAnalyzer(hidden_dim)
        self.state_evaluator = FragmentConditionedStateEvaluator(hidden_dim)

    def forward(
        self,
        atom_types: torch.Tensor,
        coords: torch.Tensor,
        features: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        query_coords: Optional[torch.Tensor] = None,
        query_features: Optional[torch.Tensor] = None,
        query_mask: Optional[torch.Tensor] = None,
        ligand_coords: Optional[torch.Tensor] = None,
        ligand_features: Optional[torch.Tensor] = None,
        ligand_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """
        完整前向传播。

        Returns:
            dict 包含:
            - pocket_embedding: (B, H)
            - interaction_field: (B, N, H)
            - hotspot_logits: (B, N)
            - interaction_logits: (B, N, 7) multi-label logits
            - hotspot_scores: compatibility alias for interaction_logits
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
            mask=mask,
        )

        # Step 3: 多热点探索
        hotspot_out = self.hotspot_engine(
            encoder_out["node_features"],
            encoder_out["coords"],
            mask=mask,
            hotspot_logits=analysis_out["hotspot_logits"],
        )

        result = {
            **encoder_out,
            **analysis_out,
            "hotspot_scores": analysis_out["interaction_logits"],
            "top_hotspot_indices": hotspot_out["hotspot_indices"],
            "top_hotspot_features": hotspot_out["hotspot_features"],
            "top_hotspot_coords": hotspot_out["hotspot_coords"],
            "hotspot_embeddings": hotspot_out["hotspot_embeddings"],
        }
        if query_coords is not None:
            if query_features is None:
                query_features = torch.zeros(
                    *query_coords.shape[:2],
                    1,
                    dtype=features.dtype,
                    device=query_coords.device,
                )
            cavity_output = self.cavity_analyzer(
                encoder_out["node_features"],
                encoder_out["coords"],
                query_coords,
                query_features,
                protein_mask=mask,
                query_mask=query_mask,
                top_n=self.hotspot_engine.top_n,
            )
            result.update(cavity_output)
            result["query_coords"] = query_coords
            result["query_input_features"] = query_features
            if ligand_coords is not None:
                if ligand_features is None:
                    ligand_features = torch.zeros(
                        *ligand_coords.shape[:2],
                        len(CAVITY_INTERACTION_TYPES),
                        dtype=features.dtype,
                        device=ligand_coords.device,
                    )
                result.update(
                    self.state_evaluator(
                        cavity_output["query_features_encoded"],
                        query_coords,
                        ligand_coords,
                        ligand_features,
                        query_mask=query_mask,
                        ligand_mask=ligand_mask,
                    )
                )
        elif ligand_coords is not None:
            raise ValueError("ligand_coords requires query_coords")
        return result

    def get_interaction_field(
        self,
        atom_types: torch.Tensor,
        coords: torch.Tensor,
        features: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        batch_idx: int = 0,
        atom_metadata: Optional[Sequence[Mapping[str, object]]] = None,
    ) -> InteractionField:
        """获取单个样本的相互作用场对象。"""
        out = self.forward(atom_types, coords, features, mask)
        return self.interaction_analyzer.build_interaction_field(
            out, out["coords"], batch_idx, atom_metadata=atom_metadata
        )

    @torch.no_grad()
    def get_residue_predictions(
        self,
        atom_types: torch.Tensor,
        coords: torch.Tensor,
        features: torch.Tensor,
        residue_indices: torch.Tensor,
        residue_metadata: Optional[Sequence[Sequence[Mapping[str, object]]]] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> list[list[dict[str, object]]]:
        """Return residue-level predictions for reporting and downstream planning."""

        from .residue_aggregation import aggregate_residue_predictions

        output = self.forward(atom_types, coords, features, mask)
        return aggregate_residue_predictions(
            output,
            residue_indices,
            residue_metadata=residue_metadata,
            mask=mask,
        )
