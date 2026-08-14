"""Public, auditable Stage 1 pocket context and English reporting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from ..core.interaction_types import InteractionFamily, OpportunityStatus
from ..data.pocket_geometry import (
    CAVITY_INTERACTION_TYPES,
    compute_widest_path,
    growth_side_mask,
)


@dataclass(frozen=True)
class PocketContext:
    """Serializable pocket-space evidence for downstream molecular planning."""

    anchor_suggestions: list[dict[str, object]]
    usable_residues: list[str]
    growth_side_residues: list[str]
    entrance_path: list[list[float]]
    clearance_profile: list[float]
    bottleneck_radius: Optional[float]
    is_growth_conditioned: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "anchor_suggestions": self.anchor_suggestions,
            "usable_residues": self.usable_residues,
            "growth_side_residues": self.growth_side_residues,
            "entrance_path": self.entrance_path,
            "clearance_profile": self.clearance_profile,
            "bottleneck_radius": self.bottleneck_radius,
            "is_growth_conditioned": self.is_growth_conditioned,
        }

    def to_english_report(self) -> str:
        """Render a cautious English description of the current pocket state."""

        lines = [
            "Pocket state (Interaction World Model)",
            f"Usable residues: {', '.join(self.usable_residues) or 'none above threshold'}.",
        ]
        if self.is_growth_conditioned:
            lines.append(
                "The context is growth-side filtered; residues and cavity points "
                "behind the attachment vector are excluded."
            )
            lines.append(
                "Growth-side residues: "
                + (", ".join(self.growth_side_residues) or "none above threshold")
                + "."
            )
        if self.anchor_suggestions:
            lines.append("Suggested fragment anchor positions:")
            for rank, anchor in enumerate(self.anchor_suggestions, start=1):
                position = anchor["position"]
                interactions = anchor["preferred_ligand_features"]
                lines.append(
                    f"- Anchor {rank} at ({position[0]:.2f}, {position[1]:.2f}, "
                    f"{position[2]:.2f}) A; score {anchor['score']:.2f}; free radius "
                    f"{anchor['free_radius']:.2f} A; preferred ligand features: "
                    f"{', '.join(interactions) or 'unspecified'}; interaction family: "
                    f"{anchor.get('interaction_family') or 'unspecified'}; current "
                    f"status: {anchor.get('status', 'UNSATISFIED')}."
                )
                if anchor.get("direction") is not None:
                    direction = anchor["direction"]
                    lines.append(
                        f"  Preferred direction vector: ({direction[0]:.2f}, "
                        f"{direction[1]:.2f}, {direction[2]:.2f}); geometry: "
                        f"{anchor.get('preferred_geometry', {})}."
                    )
                if (
                    anchor.get("expected_xp_utility_mean") is not None
                    and anchor.get("expected_xp_utility_std") is not None
                ):
                    lines.append(
                        "  Predicted XP-derived local utility "
                        f"(higher is more favorable): "
                        f"{anchor['expected_xp_utility_mean']:.2f} +/- "
                        f"{anchor['expected_xp_utility_std']:.2f}."
                    )
        if self.bottleneck_radius is None:
            lines.append("No connected static entrance path was resolved on the query grid.")
        else:
            lines.append(
                f"The widest static geometric entrance path has a bottleneck radius "
                f"of {self.bottleneck_radius:.2f} A."
            )
        lines.append(
            "These are geometry-supervised predictions for one fixed receptor "
            "conformation, not an experimentally confirmed binding mechanism or "
            "a protein-flexibility simulation. XP-derived values are model "
            "predictions and require held-out calibration before ranking compounds."
        )
        return "\n".join(lines)


def build_pocket_context(
    output: dict[str, torch.Tensor],
    *,
    query_coords: torch.Tensor,
    query_free_radius: torch.Tensor,
    query_boundary_mask: torch.Tensor,
    native_occupancy: torch.Tensor,
    protein_coords: torch.Tensor,
    residue_indices: torch.Tensor,
    residue_metadata: list[dict[str, object]],
    attachment_point: Optional[torch.Tensor] = None,
    growth_vector: Optional[torch.Tensor] = None,
    top_n: int = 10,
    residue_support_radius: float = 4.5,
    path_neighbor_radius: float = 1.25,
) -> PocketContext:
    """Build a single-complex context from cavity predictions and geometry."""

    if (attachment_point is None) != (growth_vector is None):
        raise ValueError("attachment_point and growth_vector must be provided together")
    keep = torch.ones(query_coords.shape[0], dtype=torch.bool, device=query_coords.device)
    growth_conditioned = attachment_point is not None
    if growth_conditioned:
        keep &= growth_side_mask(
            query_coords,
            attachment_point=attachment_point,
            growth_vector=growth_vector,
        )
    kept_indices = torch.nonzero(keep).flatten()
    if kept_indices.numel() == 0:
        raise ValueError("Growth-side filtering removed every cavity point")

    anchor_logits = output["query_anchor_logits"][kept_indices]
    interaction_probabilities = output["query_interaction_logits"][kept_indices].sigmoid()
    family_logits = output.get("query_family_logits")
    top_count = min(top_n, kept_indices.numel())
    local_top = torch.topk(anchor_logits, top_count).indices
    selected = kept_indices[local_top]

    metadata_by_index = {
        int(item["residue_index"]): str(item.get("residue_id", ""))
        for item in residue_metadata
    }
    anchors: list[dict[str, object]] = []
    residue_ids: set[str] = set()
    for local_index, global_index in zip(local_top.tolist(), selected.tolist()):
        probabilities = interaction_probabilities[local_index]
        features = [
            name
            for index, name in enumerate(CAVITY_INTERACTION_TYPES)
            if float(probabilities[index]) > 0.5
        ]
        distances = torch.linalg.vector_norm(
            protein_coords - query_coords[global_index], dim=-1
        )
        supporting_atoms = torch.nonzero(distances <= residue_support_radius).flatten()
        supporting_residues = sorted(
            {
                metadata_by_index.get(int(residue_indices[index]), "")
                for index in supporting_atoms.tolist()
            }
            - {""}
        )
        residue_ids.update(supporting_residues)
        direction_output = output.get("query_direction")
        geometry_output = output.get("query_geometry")
        utility_mean_output = output.get("query_xp_utility_mean")
        utility_logvar_output = output.get("query_xp_utility_logvar")
        satisfaction_output = output.get("state_satisfaction_logits")
        blocked_output = output.get("state_blocked_logits")
        status = OpportunityStatus.UNSATISFIED
        if blocked_output is not None and float(
            blocked_output[global_index].sigmoid()
        ) >= 0.5:
            status = OpportunityStatus.BLOCKED
        elif satisfaction_output is not None and float(
            satisfaction_output[global_index].sigmoid()
        ) >= 0.5:
            status = OpportunityStatus.SATISFIED
        interaction_family = None
        if family_logits is not None:
            interaction_family = list(InteractionFamily)[
                int(family_logits[global_index].argmax().item())
            ].value
        anchors.append(
            {
                "query_index": global_index,
                "position": [float(value) for value in query_coords[global_index]],
                "score": float(anchor_logits[local_index].sigmoid()),
                "occupancy_probability": float(
                    output["query_occupancy_logits"][global_index].sigmoid()
                ),
                "free_radius": float(query_free_radius[global_index]),
                "preferred_ligand_features": features,
                "interaction_family": interaction_family,
                "supporting_residues": supporting_residues,
                "direction": (
                    [float(value) for value in direction_output[global_index]]
                    if direction_output is not None
                    else None
                ),
                "preferred_geometry": (
                    {
                        "distance_A": float(geometry_output[global_index, 0]),
                        "alignment_cosine": float(geometry_output[global_index, 1]),
                        "lateral_offset_A": float(geometry_output[global_index, 2]),
                    }
                    if geometry_output is not None
                    else {}
                ),
                "expected_xp_utility_mean": (
                    float(utility_mean_output[global_index])
                    if utility_mean_output is not None
                    else None
                ),
                "expected_xp_utility_std": (
                    float(torch.exp(0.5 * utility_logvar_output[global_index]))
                    if utility_logvar_output is not None
                    else None
                ),
                "status": status.value,
            }
        )

    entrance_path: list[list[float]] = []
    clearance_profile: list[float] = []
    bottleneck_radius: Optional[float] = None
    filtered_occupancy = native_occupancy[kept_indices]
    start_local = int(torch.argmax(filtered_occupancy).item())
    try:
        path = compute_widest_path(
            query_coords[kept_indices],
            query_free_radius[kept_indices],
            start_index=start_local,
            boundary_mask=query_boundary_mask[kept_indices],
            neighbor_radius=path_neighbor_radius,
        )
        entrance_path = [[float(value) for value in point] for point in path.points]
        clearance_profile = [float(value) for value in path.clearance_profile]
        bottleneck_radius = path.bottleneck_radius
    except ValueError:
        pass

    sorted_residues = sorted(residue_ids)
    return PocketContext(
        anchor_suggestions=anchors,
        usable_residues=sorted_residues,
        growth_side_residues=sorted_residues if growth_conditioned else [],
        entrance_path=entrance_path,
        clearance_profile=clearance_profile,
        bottleneck_radius=bottleneck_radius,
        is_growth_conditioned=growth_conditioned,
    )
