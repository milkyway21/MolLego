"""Fragment-conditioned interaction-state evaluation for Stage 1."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ..data.pocket_geometry import CAVITY_INTERACTION_TYPES


class FragmentConditionedStateEvaluator(nn.Module):
    """Evaluate which protein opportunities a positioned fragment satisfies.

    Ligand features use the ligand-side role order in
    ``CAVITY_INTERACTION_TYPES``. The module predicts state, not a fragment
    policy; Stage 2 remains responsible for choosing an action.
    """

    def __init__(self, hidden_dim: int, *, num_radial_basis: int = 8) -> None:
        super().__init__()
        if num_radial_basis < 2:
            raise ValueError("num_radial_basis must be at least 2")
        self.num_interaction_types = len(CAVITY_INTERACTION_TYPES)
        centers = torch.linspace(0.0, 8.0, num_radial_basis)
        self.register_buffer("radial_centers", centers, persistent=False)
        self.radial_width = float(centers[1] - centers[0])
        input_dim = hidden_dim + self.num_interaction_types + num_radial_basis
        self.state_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.satisfaction_head = nn.Linear(hidden_dim, 1)
        self.interaction_head = nn.Linear(hidden_dim, self.num_interaction_types)
        self.blocked_head = nn.Linear(hidden_dim, 1)
        self.score_delta_head = nn.Linear(hidden_dim, 2)

    def forward(
        self,
        query_features: torch.Tensor,
        query_coords: torch.Tensor,
        ligand_coords: torch.Tensor,
        ligand_features: torch.Tensor,
        *,
        query_mask: Optional[torch.Tensor] = None,
        ligand_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Return per-query state predictions for the current fragment geometry."""

        if ligand_coords.ndim != 3 or ligand_coords.shape[-1] != 3:
            raise ValueError("ligand_coords must have shape (B, L, 3)")
        if ligand_coords.shape[1] < 1:
            raise ValueError("fragment-conditioned evaluation requires ligand atoms")
        expected_features = (*ligand_coords.shape[:2], self.num_interaction_types)
        if ligand_features.shape != expected_features:
            raise ValueError(
                "ligand_features must have shape "
                f"{expected_features} in CAVITY_INTERACTION_TYPES order"
            )
        batch_size, query_count, _ = query_features.shape
        valid_query = query_mask.bool() if query_mask is not None else torch.ones(
            batch_size, query_count, dtype=torch.bool, device=query_coords.device
        )
        valid_ligand = ligand_mask.bool() if ligand_mask is not None else torch.ones(
            ligand_coords.shape[:2], dtype=torch.bool, device=ligand_coords.device
        )
        if not torch.all(valid_ligand.any(dim=1)):
            raise ValueError("each fragment-conditioned sample needs a valid ligand atom")

        distances = torch.cdist(query_coords, ligand_coords).masked_fill(
            ~valid_ligand.unsqueeze(1), float("inf")
        )
        nearest_distance, nearest_index = distances.min(dim=-1)
        batch_index = torch.arange(batch_size, device=query_coords.device)[:, None]
        nearest_features = ligand_features[batch_index, nearest_index]
        radial = torch.exp(
            -((nearest_distance.unsqueeze(-1) - self.radial_centers) /
              max(self.radial_width, 1e-6)).square()
        )
        state = self.state_encoder(
            torch.cat((query_features, nearest_features, radial), dim=-1)
        )
        satisfaction_logits = self.satisfaction_head(state).squeeze(-1)
        interaction_logits = self.interaction_head(state)
        blocked_logits = self.blocked_head(state).squeeze(-1)
        score_delta = self.score_delta_head(state)

        mask_value = torch.finfo(satisfaction_logits.dtype).min
        satisfaction_logits = satisfaction_logits.masked_fill(~valid_query, mask_value)
        interaction_logits = interaction_logits.masked_fill(
            ~valid_query.unsqueeze(-1), mask_value
        )
        blocked_logits = blocked_logits.masked_fill(~valid_query, mask_value)
        score_delta_mean = score_delta[..., 0].masked_fill(~valid_query, 0.0)
        score_delta_logvar = score_delta[..., 1].clamp(-10.0, 10.0).masked_fill(
            ~valid_query, 0.0
        )
        nearest_index = nearest_index.masked_fill(~valid_query, -1)
        nearest_distance = nearest_distance.masked_fill(~valid_query, float("inf"))
        return {
            "state_features": state,
            "state_satisfaction_logits": satisfaction_logits,
            "state_interaction_logits": interaction_logits,
            "state_blocked_logits": blocked_logits,
            "state_score_delta_mean": score_delta_mean,
            "state_score_delta_logvar": score_delta_logvar,
            "nearest_ligand_index": nearest_index,
            "nearest_ligand_distance": nearest_distance,
        }


def compare_interaction_states(
    before_probabilities: torch.Tensor,
    after_probabilities: torch.Tensor,
    *,
    threshold: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Classify formed, preserved and lost interactions between two states."""

    if before_probabilities.shape != after_probabilities.shape:
        raise ValueError("before and after probabilities must have equal shape")
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be in (0, 1)")
    before = before_probabilities >= threshold
    after = after_probabilities >= threshold
    return {
        "formed": ~before & after,
        "preserved": before & after,
        "lost": before & ~after,
    }
