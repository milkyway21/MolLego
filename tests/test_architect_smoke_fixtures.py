"""Regression for the formal Architect operation-coverage fixtures."""

from __future__ import annotations

import torch

from molego.data.architect_stage2 import ArchitectStage2Dataset
from molego.planner.architect import ARCHITECT_OPERATIONS
from molego.planner.factory import build_architect_vocabulary
from scripts.run_architect_stage2_smoke import build_fixture_records


def test_architect_smoke_fixtures_replay_and_cover_every_operation() -> None:
    vocabulary = build_architect_vocabulary()
    samples = [
        {
            "sample_id": f"P{index}",
            "atom_types": torch.tensor([6, 7, 8]),
            "coords": torch.zeros(3, 3),
            "features": torch.zeros(3, 6),
        }
        for index in range(2)
    ]

    dataset = ArchitectStage2Dataset(
        build_fixture_records(samples, vocabulary),
        vocabulary=vocabulary,
    )
    covered = {
        action["operation"]
        for index in range(len(dataset))
        for action in dataset[index]["validated_actions"]
    }

    assert covered == {operation.value for operation in ARCHITECT_OPERATIONS}
    assert all(dataset[index]["scientific_supervision"] is False for index in range(2))
