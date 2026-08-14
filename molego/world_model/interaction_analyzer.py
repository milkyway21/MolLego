"""Interaction-field heads and residue-aware field materialization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Optional

import torch
import torch.nn as nn

from ..core.interaction_field import InteractionField, Hotspot, HotspotType
from ..data.interaction_annotations import INTERACTION_TYPES, NUM_INTERACTION_TYPES


class InteractionFieldAnalyzer(nn.Module):
    """Predict hotspotness, interaction channels and interaction intensity."""

    def __init__(
        self,
        hidden_dim: int = 512,
        num_interaction_types: int = NUM_INTERACTION_TYPES,
    ) -> None:
        super().__init__()
        if num_interaction_types != NUM_INTERACTION_TYPES:
            raise ValueError(
                "InteractionFieldAnalyzer requires the shared interaction vocabulary"
            )
        self.hidden_dim = hidden_dim
        self.num_interaction_types = num_interaction_types

        self.hotspot_head = nn.Linear(hidden_dim, 1)
        self.intensity_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )
        self.type_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_interaction_types),
        )

    def forward(
        self,
        node_features: torch.Tensor,
        hotspot_scores: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Return per-atom interaction predictions.

        ``interaction_types`` is retained as a compatibility alias for the
        canonical ``interaction_logits`` tensor.  The seven channels are
        multi-label logits; ``none`` is represented by all channels being off.
        The legacy four-channel ``hotspot_scores`` argument is accepted and
        ignored; native supervision now uses the dedicated binary hotspot head.
        """

        if mask is None and hotspot_scores is not None:
            # New positional callers may pass the mask as the second argument.
            if hotspot_scores.shape == node_features.shape[:2]:
                mask = hotspot_scores.bool()

        hotspot_logits = self.hotspot_head(node_features).squeeze(-1)
        intensity = self.intensity_head(node_features).squeeze(-1)
        interaction_logits = self.type_head(node_features)
        priority = hotspot_logits + interaction_logits.max(dim=-1).values

        donor = interaction_logits[..., INTERACTION_TYPES.index("hbond_donor")]
        acceptor = interaction_logits[..., INTERACTION_TYPES.index("hbond_acceptor")]
        hbond_none = torch.zeros_like(donor)
        hbond_logits = torch.stack([hbond_none, donor, acceptor], dim=-1)

        if mask is not None:
            valid_mask = mask.bool()
            mask_value = torch.finfo(hotspot_logits.dtype).min
            hotspot_logits = hotspot_logits.masked_fill(~valid_mask, mask_value)
            intensity = intensity.masked_fill(~valid_mask, 0.0)
            priority = priority.masked_fill(~valid_mask, mask_value)

        return {
            "hotspot_logits": hotspot_logits,
            "hotspot_probability": hotspot_logits.sigmoid(),
            "intensity": intensity,
            "interaction_logits": interaction_logits,
            "interaction_types": interaction_logits,
            "hbond_logits": hbond_logits,
            "priority": priority,
        }

    def build_interaction_field(
        self,
        output: Mapping[str, torch.Tensor],
        coords: torch.Tensor,
        batch_idx: int = 0,
        atom_metadata: Optional[Sequence[Mapping[str, object]]] = None,
        intensity_threshold: float = 0.1,
    ) -> InteractionField:
        """Materialize one batch item as an auditable ``InteractionField``."""

        intensity = output["intensity"][batch_idx]
        interaction_logits = output["interaction_logits"][batch_idx]
        coords_b = coords[batch_idx]
        interaction_probabilities = interaction_logits.sigmoid()
        type_map = {
            "hbond_donor": HotspotType.HBOND_DONOR,
            "hbond_acceptor": HotspotType.HBOND_ACCEPTOR,
            "hydrophobic": HotspotType.HYDROPHOBIC,
            "pi_stacking": HotspotType.PI_STACKING,
            "ionic": HotspotType.IONIC,
            "cation_pi": HotspotType.CATION_PI,
            "metal_or_halogen": HotspotType.METAL_OR_HALOGEN,
        }

        hotspots: list[Hotspot] = []
        for atom_index in range(intensity.shape[0]):
            if float(intensity[atom_index]) < intensity_threshold:
                continue
            type_index = int(interaction_probabilities[atom_index].argmax().item())
            type_name = INTERACTION_TYPES[type_index]
            metadata = atom_metadata[atom_index] if atom_metadata else {}
            residue_info = str(metadata.get("residue_id", ""))
            donor_probability = interaction_probabilities[
                atom_index, INTERACTION_TYPES.index("hbond_donor")
            ]
            acceptor_probability = interaction_probabilities[
                atom_index, INTERACTION_TYPES.index("hbond_acceptor")
            ]
            if donor_probability >= acceptor_probability and donor_probability > 0.5:
                hbond_role = "donor"
            elif acceptor_probability > 0.5:
                hbond_role = "acceptor"
            else:
                hbond_role = "none"
            hotspots.append(
                Hotspot(
                    hotspot_id=atom_index,
                    hotspot_type=type_map[type_name],
                    position=coords_b[atom_index].detach(),
                    interaction_intensity=float(intensity[atom_index].item()),
                    h_bond_donor_acceptor=hbond_role,
                    residue_info=residue_info,
                )
            )

        return InteractionField(
            field_intensity_map=intensity.detach(),
            field_type_map=interaction_probabilities.detach(),
            hotspots=hotspots,
            h_bond_count=sum(
                1
                for hotspot in hotspots
                if hotspot.hotspot_type
                in (HotspotType.HBOND_DONOR, HotspotType.HBOND_ACCEPTOR)
            ),
            hydrophobic_count=sum(
                1
                for hotspot in hotspots
                if hotspot.hotspot_type == HotspotType.HYDROPHOBIC
            ),
            pi_stacking_count=sum(
                1
                for hotspot in hotspots
                if hotspot.hotspot_type == HotspotType.PI_STACKING
            ),
            ionic_count=sum(
                1
                for hotspot in hotspots
                if hotspot.hotspot_type == HotspotType.IONIC
            ),
        )
