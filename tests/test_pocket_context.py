"""Tests for the public Stage 1 pocket-context output."""

from __future__ import annotations

import torch
import pytest

from molego.core.interaction_types import InteractionFamily
from molego.world_model.pocket_context import build_pocket_context


def test_context_filters_non_growth_side_and_renders_english_report() -> None:
    query_coords = torch.tensor(
        [[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
    )
    output = {
        "query_anchor_logits": torch.tensor([4.0, 3.0, 2.0, 1.0]),
        "query_occupancy_logits": torch.tensor([1.0, 1.0, 1.0, 1.0]),
        "query_interaction_logits": torch.zeros(4, 10),
        "query_family_logits": torch.zeros(4, len(InteractionFamily)),
        "query_direction": torch.tensor(
            [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0],
             [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]
        ),
        "query_geometry": torch.tensor(
            [[2.0, 0.0, 0.0], [2.0, 0.0, 0.0],
             [2.8, -0.9, 0.2], [2.0, 0.0, 0.0]]
        ),
        "query_xp_utility_mean": torch.tensor([0.0, 0.0, 1.2, 0.0]),
        "query_xp_utility_logvar": torch.zeros(4),
    }
    output["query_interaction_logits"][2, 0] = 4.0
    output["query_family_logits"][
        2, list(InteractionFamily).index(InteractionFamily.DIRECT_HBOND)
    ] = 4.0

    context = build_pocket_context(
        output,
        query_coords=query_coords,
        query_free_radius=torch.tensor([2.0, 2.0, 1.5, 1.5]),
        query_boundary_mask=torch.tensor([True, False, False, True]),
        native_occupancy=torch.tensor([0.0, 1.0, 0.0, 0.0]),
        protein_coords=torch.tensor([[1.2, 0.0, 0.0]]),
        residue_indices=torch.tensor([0]),
        residue_metadata=[{"residue_index": 0, "residue_id": "A:ASP10"}],
        attachment_point=torch.tensor([0.0, 0.0, 0.0]),
        growth_vector=torch.tensor([1.0, 0.0, 0.0]),
        top_n=3,
        path_neighbor_radius=1.01,
    )

    assert all(anchor["position"][0] >= 0.0 for anchor in context.anchor_suggestions)
    assert context.growth_side_residues == ["A:ASP10"]
    assert context.bottleneck_radius == 1.5
    typed_anchor = next(
        anchor for anchor in context.anchor_suggestions
        if anchor["query_index"] == 2
    )
    assert typed_anchor["interaction_family"] == "DIRECT_HBOND"
    assert typed_anchor["direction"] == [0.0, 1.0, 0.0]
    assert typed_anchor["expected_xp_utility_mean"] == pytest.approx(1.2)
    report = context.to_english_report()
    assert "A:ASP10" in report
    assert "static geometric" in report
    assert "growth-side" in report
