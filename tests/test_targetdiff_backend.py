"""Validated DiffDynamic TargetDiff-base adapter tests."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch

from molego.constructor.structure_refiner import (
    PocketGeometry,
    Stage4RefinementConfig,
)
from molego.constructor.targetdiff_backend import DiffDynamicTargetDiffBackend


class _FakeTargetDiffModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.call = None

    def sample_diffusion_refinement(self, **kwargs):
        self.call = kwargs
        return {"pos": kwargs["init_ligand_pos"] + 0.05}


def test_adapter_validates_checkpoint_hash_and_calls_pos_only(tmp_path):
    checkpoint = tmp_path / "targetdiff.pt"
    checkpoint.write_bytes(b"trusted-test-weights")
    expected_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    model = _FakeTargetDiffModel()
    backend = DiffDynamicTargetDiffBackend(
        model=model,
        checkpoint_path=checkpoint,
        expected_sha256=expected_hash,
        device="cpu",
        ligand_atom_mode="add_aromatic",
    )
    pocket = PocketGeometry(
        atom_numbers=(6, 7),
        coordinates=((0.0, 0.0, 0.0), (2.0, 0.0, 0.0)),
        features=(tuple([1.0] + [0.0] * 26), tuple([0.0, 1.0] + [0.0] * 25)),
    )
    config = Stage4RefinementConfig(
        targetdiff_enabled=True,
        targetdiff_time_upper=120,
        targetdiff_time_lower=10,
        targetdiff_cycles=2,
        reference_conformers=0,
    )

    output = backend.refine_positions(
        ligand_atom_numbers=(6, 6),
        ligand_positions=np.asarray([[1.0, 1.0, 1.0], [2.4, 1.0, 1.0]]),
        ligand_bonds=((0, 1, 4),),
        pocket=pocket,
        pos_only=True,
        config=config,
    )

    assert backend.validated_checkpoint is True
    assert backend.checkpoint_sha256 == expected_hash
    assert np.allclose(output, [[1.05, 1.05, 1.05], [2.45, 1.05, 1.05]])
    assert model.call["pos_only"] is True
    assert model.call["time_upper"] == 120
    assert model.call["time_lower"] == 10
    assert model.call["num_cycles"] == 2
    assert model.call["init_ligand_v"].tolist() == [2, 2]  # aromatic carbon
    assert model.call["protein_v"].shape == (2, 27)


def test_adapter_rejects_checkpoint_hash_mismatch(tmp_path):
    checkpoint = tmp_path / "targetdiff.pt"
    checkpoint.write_bytes(b"different-weights")

    with pytest.raises(ValueError, match="SHA-256"):
        DiffDynamicTargetDiffBackend(
            model=_FakeTargetDiffModel(),
            checkpoint_path=checkpoint,
            expected_sha256="0" * 64,
            device="cpu",
        )
