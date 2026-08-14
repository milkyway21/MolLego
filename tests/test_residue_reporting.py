"""Tests for residue aggregation and English pocket reporting."""

from __future__ import annotations

import torch

from molego.data.interaction_annotations import INTERACTION_TYPES
from molego.world_model.pocket_report import render_pocket_report
from molego.world_model.residue_aggregation import aggregate_residue_predictions


def test_residue_aggregation_preserves_supporting_atoms() -> None:
    output = {
        "hotspot_logits": torch.tensor([[2.0, 1.0, -2.0]]),
        "interaction_logits": torch.zeros(1, 3, len(INTERACTION_TYPES)),
        "intensity": torch.tensor([[0.8, 0.4, 0.0]]),
        "coords": torch.tensor([[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [5.0, 0.0, 0.0]]]),
    }
    output["interaction_logits"][0, 0, INTERACTION_TYPES.index("hbond_acceptor")] = 3.0
    residue_indices = torch.tensor([[0, 0, 1]])
    metadata = [[
        {"residue_index": 0, "residue_id": "A:ASP10"},
        {"residue_index": 1, "residue_id": "A:LEU11"},
    ]]

    result = aggregate_residue_predictions(output, residue_indices, metadata)

    assert result[0][0]["residue_id"] == "A:ASP10"
    assert result[0][0]["supporting_atom_indices"] == [0, 1]
    assert result[0][0]["interaction_intensities"]["hbond_acceptor"] > 0.9


def test_pocket_report_is_explicit_about_prediction_status() -> None:
    report = render_pocket_report(
        [
            {
                "residue_id": "A:ASP10",
                "hotspot_probability": 0.9,
                "intensity": 0.8,
                "interaction_intensities": {
                    "hbond_acceptor": 0.95,
                    "hydrophobic": 0.1,
                },
            }
        ]
    )

    assert "A:ASP10" in report
    assert "hydrogen-bond acceptor" in report
    assert "not experimentally confirmed mechanisms" in report
    assert "fragment growth direction" in report

