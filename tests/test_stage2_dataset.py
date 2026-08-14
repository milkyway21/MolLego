"""Deterministic, explicitly pseudo Stage-2 trajectory tests."""

from __future__ import annotations

import pytest
import torch

from molego.data.dataset import PseudoTrajectoryBuilder
from molego.data.stage2_dataset import Stage2DatasetV2, collate_stage2


def test_pseudo_trajectory_is_deterministic_and_reversible():
    builder = PseudoTrajectoryBuilder()
    first = builder.build("CCOC(=O)N")
    second = builder.build("NC(=O)OCC")

    assert first == second
    assert first.label_source == "rdkit_deterministic_pseudo"
    assert first.is_synthetic_route is False
    assert builder.replay(first) == first.canonical_smiles
    assert len(first.steps) == 6


def test_pseudo_trajectory_rejects_invalid_disconnected_and_stereo():
    builder = PseudoTrajectoryBuilder()
    with pytest.raises(ValueError, match="invalid SMILES"):
        builder.build("not-smiles")
    with pytest.raises(ValueError, match="single connected"):
        builder.build("CC.O")
    with pytest.raises(ValueError, match="stereochemistry"):
        builder.build("F[C@H](Cl)Br")


def _record(smiles: str, atoms: int):
    return {
        "sample_id": smiles,
        "smiles": smiles,
        "atom_types": torch.arange(atoms, dtype=torch.long) + 1,
        "coords": torch.zeros(atoms, 3),
        "features": torch.zeros(atoms, 6),
        "hotspot_type": 2,
        "hotspot_intensity": 0.7,
    }


def test_stage2_dataset_and_collate_match_training_contract():
    dataset = Stage2DatasetV2([_record("CCO", 4), _record("c1ccccc1", 6)])
    sample = dataset[0]

    assert sample["pseudo_supervision"] is True
    assert sample["seq_tokens"].shape == sample["action_labels"].shape
    assert sample["fragment_labels"].shape == sample["action_labels"].shape
    assert sample["prev_actions"].ndim == 0

    batch = collate_stage2([dataset[0], dataset[1]])
    assert batch["atom_types"].shape == (2, 6)
    assert batch["mask"].sum().item() == 10
    assert batch["seq_tokens"].shape[0] == 2
    assert (batch["action_labels"] == -100).any()
    assert batch["pseudo_supervision"] == [True, True]
