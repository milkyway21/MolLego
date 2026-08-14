"""Stage 4 terminal conformer rationalization tests."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from rdkit import Chem

from molego.constructor.action_executor import snapshot_from_mol
from molego.constructor.structure_refiner import (
    PocketGeometry,
    Stage4RefinementConfig,
    Stage4StructureRefiner,
)


def _distorted_butane_snapshot():
    snapshot = snapshot_from_mol(Chem.MolFromSmiles("CCCC"))
    coordinates = np.asarray(snapshot.coordinates, dtype=float)
    coordinates[2] += np.asarray([0.65, 0.45, -0.35])
    return replace(
        snapshot,
        coordinates=tuple(tuple(float(value) for value in row) for row in coordinates),
    )


def _fast_config(**overrides):
    values = {
        "reference_conformers": 3,
        "max_iterations": 500,
        "position_restraint_max_displacement": 1.0,
        "max_heavy_atom_rmsd": 2.0,
        "random_seed": 17,
    }
    values.update(overrides)
    return Stage4RefinementConfig(**values)


def test_mmff94s_refinement_preserves_graph_and_lowers_internal_energy():
    snapshot = _distorted_butane_snapshot()

    result = Stage4StructureRefiner(_fast_config()).refine(snapshot)

    assert result.accepted is True
    assert result.refined_snapshot.canonical_smiles == snapshot.canonical_smiles
    assert result.refined_snapshot.atom_mapped_smiles == snapshot.atom_mapped_smiles
    assert result.refined_snapshot.atom_numbers == snapshot.atom_numbers
    assert result.refined_snapshot.bonds == snapshot.bonds
    assert np.isfinite(np.asarray(result.refined_snapshot.coordinates)).all()
    assert result.metrics["force_field"] == "MMFF94s"
    assert result.metrics["energy_after_kcal_mol"] <= (
        result.metrics["energy_before_kcal_mol"] + 1.0e-5
    )
    assert result.metrics["estimated_strain_kcal_mol"] >= -1.0e-5
    assert result.metrics["reference_conformers_succeeded"] > 0


class _RecordingTargetDiffBackend:
    name = "targetdiff_base"
    validated_checkpoint = True
    supported_atomic_numbers = frozenset({6, 7, 8, 9, 15, 16, 17})

    def __init__(self, displacement: float = 0.1):
        self.displacement = displacement
        self.calls = []

    def refine_positions(self, **kwargs):
        self.calls.append(kwargs)
        positions = np.asarray(kwargs["ligand_positions"], dtype=float)
        return positions + np.asarray([self.displacement, 0.0, 0.0])


def test_validated_targetdiff_is_pos_only_and_followed_by_force_field():
    snapshot = _distorted_butane_snapshot()
    backend = _RecordingTargetDiffBackend()
    pocket = PocketGeometry(
        atom_numbers=(6, 7),
        coordinates=((20.0, 20.0, 20.0), (22.0, 20.0, 20.0)),
    )
    config = _fast_config(targetdiff_enabled=True)

    result = Stage4StructureRefiner(
        config,
        targetdiff_backend=backend,
        pocket=pocket,
    ).refine(snapshot)

    assert result.accepted is True
    assert len(backend.calls) == 1
    assert backend.calls[0]["pos_only"] is True
    assert backend.calls[0]["config"] is config
    assert result.diffusion["used"] is True
    assert result.diffusion["backend"] == "targetdiff_base"
    assert result.metrics["force_field"] == "MMFF94s"


def test_unvalidated_targetdiff_checkpoint_is_never_executed():
    snapshot = _distorted_butane_snapshot()
    backend = _RecordingTargetDiffBackend()
    backend.validated_checkpoint = False

    result = Stage4StructureRefiner(
        _fast_config(targetdiff_enabled=True),
        targetdiff_backend=backend,
    ).refine(snapshot)

    assert result.accepted is True
    assert backend.calls == []
    assert result.diffusion["used"] is False
    assert result.diffusion["skip_reason"] == "checkpoint_not_validated"


def test_large_diffusion_pose_drift_is_rejected_without_corrupting_input():
    snapshot = _distorted_butane_snapshot()
    backend = _RecordingTargetDiffBackend(displacement=50.0)

    result = Stage4StructureRefiner(
        _fast_config(targetdiff_enabled=True, max_heavy_atom_rmsd=2.0),
        targetdiff_backend=backend,
    ).refine(snapshot)

    assert result.accepted is False
    assert result.status == "retained_input"
    assert result.refined_snapshot.coordinates == snapshot.coordinates
    assert result.rejection_reasons == ("pose_drift_exceeds_limit",)


def test_unsupported_targetdiff_element_falls_back_to_force_field():
    snapshot = snapshot_from_mol(Chem.MolFromSmiles("CCBr"))
    backend = _RecordingTargetDiffBackend()

    result = Stage4StructureRefiner(
        _fast_config(targetdiff_enabled=True),
        targetdiff_backend=backend,
    ).refine(snapshot)

    assert result.accepted is True
    assert backend.calls == []
    assert result.diffusion["skip_reason"] == "unsupported_ligand_elements"


def test_mirrored_chiral_coordinates_are_rejected():
    snapshot = snapshot_from_mol(Chem.MolFromSmiles("C[C@H](O)C(=O)O"))

    class MirroringBackend(_RecordingTargetDiffBackend):
        def refine_positions(self, **kwargs):
            self.calls.append(kwargs)
            positions = np.asarray(kwargs["ligand_positions"], dtype=float).copy()
            positions[:, 0] *= -1.0
            return positions

    result = Stage4StructureRefiner(
        _fast_config(
            targetdiff_enabled=True,
            max_heavy_atom_rmsd=20.0,
            position_restraint_max_displacement=0.1,
        ),
        targetdiff_backend=MirroringBackend(),
    ).refine(snapshot)

    assert result.accepted is False
    assert "stereochemistry_changed" in result.rejection_reasons
    assert result.metrics["stereochemistry_preserved"] is False
    assert result.refined_snapshot.coordinates == snapshot.coordinates
