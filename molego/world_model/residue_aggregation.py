"""Residue-level views of atom-level World Model predictions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from ..data.interaction_annotations import INTERACTION_TYPES


def aggregate_residue_predictions(
    output: Mapping[str, torch.Tensor],
    residue_indices: torch.Tensor,
    residue_metadata: Sequence[Sequence[Mapping[str, object]]] | None = None,
    mask: torch.Tensor | None = None,
) -> list[list[dict[str, object]]]:
    """Aggregate atom predictions by residue using max evidence pooling.

    Max pooling is intentional for this reporting layer: a residue is
    considered relevant when at least one of its atoms supports an interaction.
    The learned atom-level tensors remain the training representation.
    """

    hotspot_probability = output["hotspot_logits"].sigmoid()
    interaction_probability = output["interaction_logits"].sigmoid()
    intensity = output["intensity"]
    residue_indices = residue_indices.to(hotspot_probability.device)
    if mask is not None:
        mask = mask.to(hotspot_probability.device)
    if residue_indices.ndim != 2:
        raise ValueError("residue_indices must have shape (B, N)")
    if hotspot_probability.shape != residue_indices.shape:
        raise ValueError("residue_indices and hotspot predictions have incompatible shapes")

    batch_size = residue_indices.shape[0]
    if mask is None:
        valid_mask = residue_indices >= 0
    else:
        valid_mask = mask.bool() & (residue_indices >= 0)

    results: list[list[dict[str, object]]] = []
    for batch_index in range(batch_size):
        sample_metadata = (
            residue_metadata[batch_index]
            if residue_metadata is not None and batch_index < len(residue_metadata)
            else []
        )
        sample_results: list[dict[str, object]] = []
        residue_ids = torch.unique(residue_indices[batch_index][valid_mask[batch_index]])
        for residue_index_tensor in residue_ids:
            residue_index = int(residue_index_tensor.item())
            atom_mask = valid_mask[batch_index] & (
                residue_indices[batch_index] == residue_index
            )
            atom_indices = torch.nonzero(atom_mask).flatten()
            type_probabilities = interaction_probability[batch_index, atom_mask].amax(dim=0)
            hotspot_score = hotspot_probability[batch_index, atom_mask].amax()
            intensity_score = intensity[batch_index, atom_mask].amax()
            coords = output.get("coords")
            centroid = (
                coords[batch_index, atom_mask].mean(dim=0).detach().cpu().tolist()
                if coords is not None
                else None
            )
            metadata = dict(sample_metadata[residue_index]) if residue_index < len(sample_metadata) else {}
            metadata.setdefault("residue_index", residue_index)
            metadata.setdefault("residue_id", f"residue_{residue_index}")
            sample_results.append(
                {
                    **metadata,
                    "position": centroid,
                    "hotspot_probability": float(hotspot_score.item()),
                    "interaction_intensities": {
                        name: float(type_probabilities[type_index].item())
                        for type_index, name in enumerate(INTERACTION_TYPES)
                    },
                    "intensity": float(intensity_score.item()),
                    "supporting_atom_indices": [
                        int(atom_index.item()) for atom_index in atom_indices
                    ],
                }
            )
        sample_results.sort(
            key=lambda item: (
                float(item["hotspot_probability"]),
                float(item["intensity"]),
            ),
            reverse=True,
        )
        results.append(sample_results)
    return results
