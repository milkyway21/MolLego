"""Protein-conditioned predictions on ligand-defined free-space query points."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ..data.pocket_geometry import CAVITY_INTERACTION_TYPES
from ..core.interaction_types import InteractionFamily


class CavityQueryAnalyzer(nn.Module):
    """Pool nearby protein features and score cavity query points."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        query_feature_dim: int = 1,
        max_neighbors: int = 16,
        neighbor_radius: float = 8.0,
    ) -> None:
        super().__init__()
        self.max_neighbors = max_neighbors
        self.neighbor_radius = float(neighbor_radius)
        self.query_encoder = nn.Sequential(
            nn.Linear(hidden_dim + query_feature_dim + 1, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.occupancy_head = nn.Linear(hidden_dim, 1)
        self.interaction_head = nn.Linear(hidden_dim, len(CAVITY_INTERACTION_TYPES))
        self.family_head = nn.Linear(hidden_dim, len(InteractionFamily))
        self.anchor_head = nn.Linear(hidden_dim, 1)
        self.direction_attention = nn.Sequential(
            nn.Linear(2 * hidden_dim + 1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.geometry_head = nn.Linear(hidden_dim, 3)
        self.xp_utility_head = nn.Linear(hidden_dim, 2)

    def forward(
        self,
        protein_features: torch.Tensor,
        protein_coords: torch.Tensor,
        query_coords: torch.Tensor,
        query_features: torch.Tensor,
        *,
        protein_mask: Optional[torch.Tensor] = None,
        query_mask: Optional[torch.Tensor] = None,
        top_n: int = 10,
    ) -> dict[str, torch.Tensor]:
        batch_size, protein_count, _ = protein_features.shape
        query_count = query_coords.shape[1]
        valid_protein = protein_mask.bool() if protein_mask is not None else torch.ones(
            batch_size, protein_count, dtype=torch.bool, device=protein_coords.device
        )
        valid_query = query_mask.bool() if query_mask is not None else torch.ones(
            batch_size, query_count, dtype=torch.bool, device=query_coords.device
        )
        distances = torch.cdist(query_coords, protein_coords).masked_fill(
            ~valid_protein.unsqueeze(1), float("inf")
        )
        neighbor_count = min(self.max_neighbors, protein_count)
        neighbor_dist, neighbor_idx = torch.topk(
            distances, neighbor_count, dim=-1, largest=False
        )
        neighbor_valid = neighbor_dist <= self.neighbor_radius
        max_distance_value = torch.finfo(neighbor_dist.dtype).max
        weights = torch.softmax(
            -neighbor_dist.masked_fill(~neighbor_valid, max_distance_value), dim=-1
        ) * neighbor_valid.to(protein_features.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        batch_idx = torch.arange(batch_size, device=protein_coords.device)[:, None, None]
        neighbors = protein_features[batch_idx, neighbor_idx]
        context = (neighbors * weights.unsqueeze(-1)).sum(dim=2)
        neighbor_coords = protein_coords[batch_idx, neighbor_idx]
        relative_vectors = neighbor_coords - query_coords.unsqueeze(2)
        unit_vectors = relative_vectors / neighbor_dist.unsqueeze(-1).clamp_min(1e-8)
        nearest_distance = neighbor_dist[..., :1].clamp_max(self.neighbor_radius)
        query_state = self.query_encoder(
            torch.cat([context, query_features, nearest_distance], dim=-1)
        )
        direction_logits = self.direction_attention(
            torch.cat(
                (
                    neighbors,
                    query_state.unsqueeze(2).expand(-1, -1, neighbor_count, -1),
                    neighbor_dist.clamp_max(self.neighbor_radius).unsqueeze(-1),
                ),
                dim=-1,
            )
        ).squeeze(-1)
        direction_weights = torch.softmax(
            direction_logits.masked_fill(
                ~neighbor_valid, torch.finfo(direction_logits.dtype).min
            ),
            dim=-1,
        ) * neighbor_valid.to(protein_features.dtype)
        direction_weights = direction_weights / direction_weights.sum(
            dim=-1, keepdim=True
        ).clamp_min(1e-8)
        direction = (
            unit_vectors * direction_weights.unsqueeze(-1)
        ).sum(dim=2)
        direction = torch.nn.functional.normalize(direction, dim=-1, eps=1e-8)
        occupancy_logits = self.occupancy_head(query_state).squeeze(-1)
        interaction_logits = self.interaction_head(query_state)
        family_logits = self.family_head(query_state)
        anchor_logits = self.anchor_head(query_state).squeeze(-1)
        raw_geometry = self.geometry_head(query_state)
        geometry = torch.stack(
            (
                torch.nn.functional.softplus(raw_geometry[..., 0]),
                raw_geometry[..., 1].tanh(),
                torch.nn.functional.softplus(raw_geometry[..., 2]),
            ),
            dim=-1,
        )
        xp_utility = self.xp_utility_head(query_state)
        xp_utility_mean = xp_utility[..., 0]
        xp_utility_logvar = xp_utility[..., 1].clamp(-10.0, 10.0)
        mask_value = torch.finfo(occupancy_logits.dtype).min
        occupancy_logits = occupancy_logits.masked_fill(~valid_query, mask_value)
        anchor_logits = anchor_logits.masked_fill(~valid_query, mask_value)
        interaction_logits = interaction_logits.masked_fill(
            ~valid_query.unsqueeze(-1), mask_value
        )
        family_logits = family_logits.masked_fill(
            ~valid_query.unsqueeze(-1), mask_value
        )
        direction = direction.masked_fill(~valid_query.unsqueeze(-1), 0.0)
        geometry = geometry.masked_fill(~valid_query.unsqueeze(-1), 0.0)
        xp_utility_mean = xp_utility_mean.masked_fill(~valid_query, 0.0)
        xp_utility_logvar = xp_utility_logvar.masked_fill(~valid_query, 0.0)
        top_count = min(top_n, query_count)
        top_scores, top_indices = torch.topk(anchor_logits, top_count, dim=1)
        gather_batch = torch.arange(batch_size, device=query_coords.device)[:, None]
        return {
            "query_features_encoded": query_state,
            "query_occupancy_logits": occupancy_logits,
            "query_interaction_logits": interaction_logits,
            "query_family_logits": family_logits,
            "query_anchor_logits": anchor_logits,
            "query_direction": direction,
            "query_geometry": geometry,
            "query_xp_utility_mean": xp_utility_mean,
            "query_xp_utility_logvar": xp_utility_logvar,
            "top_anchor_scores": top_scores,
            "top_anchor_indices": top_indices,
            "top_anchor_coords": query_coords[gather_batch, top_indices],
        }
