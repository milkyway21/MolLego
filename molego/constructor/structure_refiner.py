"""Stage 4 terminal conformer rationalization.

This module deliberately separates coordinate proposal from chemical-energy
relaxation.  A validated TargetDiff-compatible backend may propose coordinates,
but it is restricted to ``pos_only`` operation.  RDKit then performs a restrained
MMFF94s (or UFF fallback) minimization while the molecular graph remains fixed.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from ..design.protocol import DesignState, MoleculeSnapshot
from .action_executor import _mol_from_snapshot


_TARGETDIFF_ATOMIC_NUMBERS = frozenset({6, 7, 8, 9, 15, 16, 17})


@dataclass(frozen=True)
class PocketGeometry:
    """Pocket atoms used for clash diagnostics and diffusion conditioning."""

    atom_numbers: tuple[int, ...]
    coordinates: tuple[tuple[float, float, float], ...]
    features: tuple[tuple[float, ...], ...] = ()

    def __post_init__(self) -> None:
        if len(self.atom_numbers) != len(self.coordinates):
            raise ValueError("pocket atom numbers and coordinates must match")
        if self.features and len(self.features) != len(self.atom_numbers):
            raise ValueError("pocket features and atoms must match")
        if any(number <= 0 for number in self.atom_numbers):
            raise ValueError("pocket atomic numbers must be positive")
        coordinates = np.asarray(self.coordinates, dtype=float)
        if coordinates.size and (
            coordinates.shape != (len(self.atom_numbers), 3)
            or not np.isfinite(coordinates).all()
        ):
            raise ValueError("pocket coordinates must be finite (N, 3) values")


@dataclass(frozen=True)
class Stage4RefinementConfig:
    """Configurable Stage 4 safety and force-field settings."""

    enabled: bool = True
    targetdiff_enabled: bool = False
    targetdiff_time_upper: int = 200
    targetdiff_time_lower: int = 0
    targetdiff_cycles: int = 1
    force_field: str = "MMFF94s"
    max_iterations: int = 500
    force_tolerance: float = 1.0e-4
    energy_tolerance: float = 1.0e-6
    energy_acceptance_tolerance: float = 1.0e-5
    require_convergence: bool = True
    position_restraint_max_displacement: float = 0.5
    position_restraint_force_constant: float = 100.0
    nonbonded_threshold: float = 10.0
    max_heavy_atom_rmsd: float = 2.0
    min_protein_ligand_vdw_ratio: float = 0.75
    clash_ratio_tolerance: float = 1.0e-3
    reference_conformers: int = 20
    random_seed: int = 42

    def __post_init__(self) -> None:
        if self.force_field not in {"MMFF94", "MMFF94s", "UFF"}:
            raise ValueError("force_field must be MMFF94, MMFF94s, or UFF")
        positive_ints = {
            "max_iterations": self.max_iterations,
            "targetdiff_cycles": self.targetdiff_cycles,
        }
        if any(value < 1 for value in positive_ints.values()):
            raise ValueError("iteration, cycle, and sample counts must be positive")
        if self.reference_conformers < 0:
            raise ValueError("reference_conformers cannot be negative")
        if not 0 <= self.targetdiff_time_lower < self.targetdiff_time_upper:
            raise ValueError("TargetDiff time bounds are invalid")
        positive_floats = (
            self.force_tolerance,
            self.energy_tolerance,
            self.position_restraint_force_constant,
            self.nonbonded_threshold,
            self.max_heavy_atom_rmsd,
            self.min_protein_ligand_vdw_ratio,
        )
        if any(value <= 0 or not math.isfinite(value) for value in positive_floats):
            raise ValueError("Stage 4 thresholds must be finite and positive")
        if self.position_restraint_max_displacement < 0:
            raise ValueError("position restraint displacement cannot be negative")
        if self.energy_acceptance_tolerance < 0 or self.clash_ratio_tolerance < 0:
            raise ValueError("acceptance tolerances cannot be negative")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> Stage4RefinementConfig:
        """Build a strict config from a Hydra-compatible mapping."""
        if values is None:
            return cls()
        allowed = set(cls.__dataclass_fields__)
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"unknown Stage 4 config fields: {sorted(unknown)}")
        return cls(**dict(values))


@runtime_checkable
class TargetDiffRefinementBackend(Protocol):
    """Narrow adapter contract for validated TargetDiff/DiffDynamic models."""

    name: str
    validated_checkpoint: bool
    supported_atomic_numbers: frozenset[int]

    def refine_positions(
        self,
        *,
        ligand_atom_numbers: Sequence[int],
        ligand_positions: np.ndarray,
        ligand_bonds: Sequence[tuple[int, int, int]],
        pocket: PocketGeometry | None,
        pos_only: bool,
        config: Stage4RefinementConfig,
    ) -> np.ndarray:
        """Return one heavy-atom coordinate proposal without changing topology."""


@dataclass(frozen=True)
class Stage4RefinementResult:
    """Refinement output plus JSON-safe evidence for protocol transcripts."""

    refined_snapshot: MoleculeSnapshot
    accepted: bool
    status: str
    metrics: dict[str, float | int | bool | str | None] = field(default_factory=dict)
    diffusion: dict[str, Any] = field(default_factory=dict)
    rejection_reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "accepted": self.accepted,
            "metrics": self.metrics,
            "diffusion": self.diffusion,
            "rejection_reasons": list(self.rejection_reasons),
            "warnings": list(self.warnings),
        }


class Stage4StructureRefiner:
    """Rationalize one Stage2/3 terminal conformer without changing its graph."""

    def __init__(
        self,
        config: Stage4RefinementConfig | None = None,
        *,
        targetdiff_backend: TargetDiffRefinementBackend | None = None,
        pocket: PocketGeometry | None = None,
    ) -> None:
        self.config = config or Stage4RefinementConfig()
        self.targetdiff_backend = targetdiff_backend
        self.pocket = pocket

    def refine_state(self, state: DesignState) -> DesignState:
        """Refine a terminal protocol state and attach structured Stage 4 evidence."""
        result = self.refine(state.molecule)
        metadata = dict(state.metadata)
        metadata["stage4"] = result.to_dict()
        return replace(state, molecule=result.refined_snapshot, metadata=metadata)

    def refine(self, snapshot: MoleculeSnapshot) -> Stage4RefinementResult:
        """Propose, locally relax, validate, and conditionally accept coordinates."""
        if not self.config.enabled:
            return self._unchanged(snapshot, "disabled", diffusion=self._diffusion_disabled())
        if snapshot.is_empty:
            return self._unchanged(snapshot, "empty_molecule", diffusion=self._diffusion_disabled())

        try:
            mol = self._molecule_with_coordinates(snapshot)
        except Exception:
            return self._unchanged(
                snapshot,
                "invalid_input",
                rejection_reasons=("snapshot_cannot_be_reconstructed",),
                diffusion=self._diffusion_disabled(),
            )

        input_positions = self._heavy_positions(mol)
        candidate_positions, diffusion, diffusion_warnings = self._diffusion_proposal(
            snapshot, input_positions
        )
        self._set_heavy_positions(mol, candidate_positions)

        try:
            relaxation = self._relax(mol)
        except Exception:
            return self._unchanged(
                snapshot,
                "force_field_failed",
                rejection_reasons=("force_field_optimization_failed",),
                warnings=tuple(diffusion_warnings),
                diffusion=diffusion,
            )

        output_positions = relaxation["positions"]
        energy_before = float(relaxation["energy_before"])
        energy_after = float(relaxation["energy_after"])
        force_field = str(relaxation["force_field"])
        status_code = int(relaxation["status_code"])
        converged = status_code == 0
        pose_rmsd = self._direct_rmsd(input_positions, output_positions)
        stereo_preserved, stereocenter_count, stereobond_count = (
            self._stereochemistry_preserved(mol, output_positions)
        )
        max_displacement = float(
            np.linalg.norm(output_positions - input_positions, axis=1).max(initial=0.0)
        )
        clash_before = self._clash_metrics(snapshot.atom_numbers, input_positions)
        clash_after = self._clash_metrics(snapshot.atom_numbers, output_positions)
        reference_energy, reference_successes = self._reference_energy(mol, force_field)
        estimated_strain = (
            max(0.0, energy_after - reference_energy)
            if reference_energy is not None
            else None
        )

        reasons: list[str] = []
        if self.config.require_convergence and not converged:
            reasons.append("force_field_not_converged")
        if energy_after > energy_before + self.config.energy_acceptance_tolerance:
            reasons.append("force_field_energy_increased")
        if pose_rmsd > self.config.max_heavy_atom_rmsd:
            reasons.append("pose_drift_exceeds_limit")
        if not stereo_preserved:
            reasons.append("stereochemistry_changed")
        if self._clashes_worsened(clash_before, clash_after):
            reasons.append("pocket_clashes_worsened")

        metrics: dict[str, float | int | bool | str | None] = {
            "force_field": force_field,
            "force_field_status_code": status_code,
            "force_field_converged": converged,
            "energy_before_kcal_mol": energy_before,
            "energy_after_kcal_mol": energy_after,
            "energy_delta_kcal_mol": energy_after - energy_before,
            "heavy_atom_rmsd_angstrom": pose_rmsd,
            "max_atom_displacement_angstrom": max_displacement,
            "reference_min_energy_kcal_mol": reference_energy,
            "estimated_strain_kcal_mol": estimated_strain,
            "reference_conformers_succeeded": reference_successes,
            "pocket_clash_count_before": clash_before[0],
            "pocket_clash_count_after": clash_after[0],
            "min_protein_ligand_vdw_ratio_before": clash_before[1],
            "min_protein_ligand_vdw_ratio_after": clash_after[1],
            "topology_preserved": True,
            "stereochemistry_preserved": stereo_preserved,
            "specified_stereocenters": stereocenter_count,
            "specified_stereobonds": stereobond_count,
        }
        if reasons:
            return self._unchanged(
                snapshot,
                "retained_input",
                rejection_reasons=tuple(reasons),
                warnings=tuple(diffusion_warnings),
                diffusion=diffusion,
                metrics=metrics,
            )

        properties = dict(snapshot.properties)
        properties.update(
            {
                "stage4_energy_kcal_mol": energy_after,
                "stage4_energy_delta_kcal_mol": energy_after - energy_before,
                "stage4_heavy_atom_rmsd_angstrom": pose_rmsd,
            }
        )
        if estimated_strain is not None:
            properties["stage4_estimated_strain_kcal_mol"] = estimated_strain
        if clash_after[1] is not None:
            properties["stage4_min_protein_ligand_vdw_ratio"] = clash_after[1]
        refined = replace(
            snapshot,
            coordinates=tuple(
                tuple(float(value) for value in row) for row in output_positions
            ),
            properties=properties,
        )
        status = "refined" if converged else "refined_unconverged"
        return Stage4RefinementResult(
            refined_snapshot=refined,
            accepted=True,
            status=status,
            metrics=metrics,
            diffusion=diffusion,
            warnings=tuple(diffusion_warnings),
        )

    def _diffusion_proposal(
        self,
        snapshot: MoleculeSnapshot,
        positions: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, Any], list[str]]:
        requested = self.config.targetdiff_enabled
        evidence: dict[str, Any] = {
            "requested": requested,
            "used": False,
            "backend": None,
            "pos_only": True,
            "checkpoint_validated": False,
            "skip_reason": None,
        }
        if not requested:
            evidence["skip_reason"] = "disabled"
            return positions.copy(), evidence, []
        backend = self.targetdiff_backend
        if backend is None:
            evidence["skip_reason"] = "backend_unavailable"
            return positions.copy(), evidence, []
        evidence["backend"] = str(getattr(backend, "name", type(backend).__name__))
        validated = bool(getattr(backend, "validated_checkpoint", False))
        evidence["checkpoint_validated"] = validated
        if not validated:
            evidence["skip_reason"] = "checkpoint_not_validated"
            return positions.copy(), evidence, []
        supported = frozenset(
            getattr(backend, "supported_atomic_numbers", _TARGETDIFF_ATOMIC_NUMBERS)
        )
        if not set(snapshot.atom_numbers).issubset(supported):
            evidence["skip_reason"] = "unsupported_ligand_elements"
            return positions.copy(), evidence, []
        try:
            proposed = backend.refine_positions(
                ligand_atom_numbers=snapshot.atom_numbers,
                ligand_positions=positions.copy(),
                ligand_bonds=snapshot.bonds,
                pocket=self.pocket,
                pos_only=True,
                config=self.config,
            )
            if hasattr(proposed, "detach"):
                proposed = proposed.detach().cpu().numpy()
            proposed_array = np.asarray(proposed, dtype=float)
            if proposed_array.shape != positions.shape or not np.isfinite(proposed_array).all():
                raise ValueError("invalid TargetDiff coordinates")
        except Exception:
            evidence["skip_reason"] = "backend_error"
            return positions.copy(), evidence, ["TargetDiff proposal failed; used force field only"]
        evidence["used"] = True
        return proposed_array, evidence, []

    def _molecule_with_coordinates(self, snapshot: MoleculeSnapshot) -> Chem.Mol:
        mol = _mol_from_snapshot(snapshot)
        if snapshot.coordinates:
            conformer = Chem.Conformer(mol.GetNumAtoms())
            for index, coordinate in enumerate(snapshot.coordinates):
                conformer.SetAtomPosition(index, coordinate)
            mol.RemoveAllConformers()
            mol.AddConformer(conformer, assignId=True)
            return mol

        work = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = self.config.random_seed
        if AllChem.EmbedMolecule(work, params) != 0:
            raise ValueError("RDKit could not embed the molecule")
        return Chem.RemoveHs(work)

    @staticmethod
    def _heavy_positions(mol: Chem.Mol) -> np.ndarray:
        conformer = mol.GetConformer()
        return np.asarray(
            [list(conformer.GetAtomPosition(index)) for index in range(mol.GetNumAtoms())],
            dtype=float,
        )

    @staticmethod
    def _set_heavy_positions(mol: Chem.Mol, positions: np.ndarray) -> None:
        conformer = mol.GetConformer()
        for index, coordinate in enumerate(positions):
            conformer.SetAtomPosition(index, coordinate)

    def _relax(self, mol: Chem.Mol) -> dict[str, Any]:
        heavy_count = mol.GetNumAtoms()
        work = Chem.AddHs(Chem.Mol(mol), addCoords=True)
        force_field_name = self.config.force_field
        factory = self._force_field_factory(work, force_field_name)
        if factory is None and force_field_name != "UFF":
            force_field_name = "UFF"
            factory = self._force_field_factory(work, force_field_name)
        if factory is None:
            raise ValueError("no force-field parameters available")

        energy_before = float(factory().CalcEnergy())
        optimizer = factory()
        for atom_index in range(heavy_count):
            if force_field_name.startswith("MMFF"):
                optimizer.MMFFAddPositionConstraint(
                    atom_index,
                    self.config.position_restraint_max_displacement,
                    self.config.position_restraint_force_constant,
                )
            else:
                optimizer.UFFAddPositionConstraint(
                    atom_index,
                    self.config.position_restraint_max_displacement,
                    self.config.position_restraint_force_constant,
                )
        status_code = optimizer.Minimize(
            self.config.max_iterations,
            self.config.force_tolerance,
            self.config.energy_tolerance,
        )
        energy_after = float(factory().CalcEnergy())
        positions = np.asarray(
            [
                list(work.GetConformer().GetAtomPosition(index))
                for index in range(heavy_count)
            ],
            dtype=float,
        )
        if not np.isfinite(positions).all() or not all(
            math.isfinite(value) for value in (energy_before, energy_after)
        ):
            raise ValueError("force field returned non-finite values")
        return {
            "positions": positions,
            "energy_before": energy_before,
            "energy_after": energy_after,
            "force_field": force_field_name,
            "status_code": status_code,
        }

    def _force_field_factory(self, mol: Chem.Mol, name: str):
        if name.startswith("MMFF"):
            if not AllChem.MMFFHasAllMoleculeParams(mol):
                return None
            properties = AllChem.MMFFGetMoleculeProperties(
                mol, mmffVariant=name
            )
            if properties is None:
                return None

            def factory():
                field = AllChem.MMFFGetMoleculeForceField(
                    mol,
                    properties,
                    nonBondedThresh=self.config.nonbonded_threshold,
                )
                if field is None:
                    raise ValueError("MMFF force field could not be constructed")
                return field

            return factory
        if not AllChem.UFFHasAllMoleculeParams(mol):
            return None

        def factory():
            field = AllChem.UFFGetMoleculeForceField(
                mol, vdwThresh=self.config.nonbonded_threshold
            )
            if field is None:
                raise ValueError("UFF force field could not be constructed")
            return field

        return factory

    def _reference_energy(
        self,
        mol: Chem.Mol,
        force_field_name: str,
    ) -> tuple[float | None, int]:
        count = self.config.reference_conformers
        if count == 0:
            return None, 0
        reference = Chem.AddHs(_mol_from_snapshot(
            MoleculeSnapshot(
                canonical_smiles=Chem.MolToSmiles(mol, canonical=True),
                atom_mapped_smiles=None,
                atom_numbers=tuple(atom.GetAtomicNum() for atom in mol.GetAtoms()),
            )
        ))
        params = AllChem.ETKDGv3()
        params.randomSeed = self.config.random_seed
        conformer_ids = AllChem.EmbedMultipleConfs(
            reference, numConfs=count, params=params
        )
        energies: list[float] = []
        for conformer_id in conformer_ids:
            factory = self._force_field_factory_for_conformer(
                reference, force_field_name, int(conformer_id)
            )
            if factory is None:
                continue
            try:
                field = factory()
                status = field.Minimize(
                    self.config.max_iterations,
                    self.config.force_tolerance,
                    self.config.energy_tolerance,
                )
                energy = float(factory().CalcEnergy())
            except Exception:
                continue
            if status == 0 and math.isfinite(energy):
                energies.append(energy)
        return (min(energies), len(energies)) if energies else (None, 0)

    def _force_field_factory_for_conformer(
        self,
        mol: Chem.Mol,
        name: str,
        conformer_id: int,
    ):
        if name.startswith("MMFF"):
            properties = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant=name)
            if properties is None:
                return None

            def factory():
                return AllChem.MMFFGetMoleculeForceField(
                    mol,
                    properties,
                    nonBondedThresh=self.config.nonbonded_threshold,
                    confId=conformer_id,
                )

            return factory
        if not AllChem.UFFHasAllMoleculeParams(mol):
            return None

        def factory():
            return AllChem.UFFGetMoleculeForceField(
                mol,
                vdwThresh=self.config.nonbonded_threshold,
                confId=conformer_id,
            )

        return factory

    def _clash_metrics(
        self,
        ligand_atom_numbers: Sequence[int],
        ligand_positions: np.ndarray,
    ) -> tuple[int | None, float | None]:
        if self.pocket is None or not self.pocket.atom_numbers:
            return None, None
        table = Chem.GetPeriodicTable()
        ligand_radii = np.asarray(
            [table.GetRvdw(number) for number in ligand_atom_numbers], dtype=float
        )
        pocket_radii = np.asarray(
            [table.GetRvdw(number) for number in self.pocket.atom_numbers], dtype=float
        )
        pocket_positions = np.asarray(self.pocket.coordinates, dtype=float)
        distances = np.linalg.norm(
            ligand_positions[:, None, :] - pocket_positions[None, :, :], axis=2
        )
        ratios = distances / (ligand_radii[:, None] + pocket_radii[None, :])
        threshold = self.config.min_protein_ligand_vdw_ratio
        return int(np.count_nonzero(ratios < threshold)), float(ratios.min())

    def _clashes_worsened(
        self,
        before: tuple[int | None, float | None],
        after: tuple[int | None, float | None],
    ) -> bool:
        if before[0] is None or after[0] is None:
            return False
        if after[0] > before[0]:
            return True
        if after[0] == 0:
            return False
        assert before[1] is not None and after[1] is not None
        return after[1] + self.config.clash_ratio_tolerance < before[1]

    @staticmethod
    def _direct_rmsd(before: np.ndarray, after: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.sum((after - before) ** 2, axis=1))))

    @staticmethod
    def _stereochemistry_preserved(
        mol: Chem.Mol,
        positions: np.ndarray,
    ) -> tuple[bool, int, int]:
        expected = Chem.Mol(mol)
        Chem.AssignStereochemistry(expected, cleanIt=True, force=True)
        expected_atoms = {}
        for atom in expected.GetAtoms():
            if atom.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED:
                continue
            label = (
                atom.GetProp("_CIPCode")
                if atom.HasProp("_CIPCode")
                else str(atom.GetChiralTag())
            )
            expected_atoms[atom.GetIdx()] = label
        expected_bonds = {
            bond.GetIdx(): str(bond.GetStereo())
            for bond in expected.GetBonds()
            if bond.GetStereo() != Chem.BondStereo.STEREONONE
        }
        if not expected_atoms and not expected_bonds:
            return True, 0, 0

        inferred = Chem.Mol(expected)
        conformer = inferred.GetConformer()
        for index, coordinate in enumerate(positions):
            conformer.SetAtomPosition(index, coordinate)
        Chem.AssignStereochemistryFrom3D(
            inferred, confId=conformer.GetId(), replaceExistingTags=True
        )
        Chem.AssignStereochemistry(inferred, cleanIt=True, force=True)
        for index, expected_label in expected_atoms.items():
            atom = inferred.GetAtomWithIdx(index)
            actual_label = (
                atom.GetProp("_CIPCode")
                if atom.HasProp("_CIPCode")
                else str(atom.GetChiralTag())
            )
            if actual_label != expected_label:
                return False, len(expected_atoms), len(expected_bonds)
        for index, expected_label in expected_bonds.items():
            if str(inferred.GetBondWithIdx(index).GetStereo()) != expected_label:
                return False, len(expected_atoms), len(expected_bonds)
        return True, len(expected_atoms), len(expected_bonds)

    @staticmethod
    def _diffusion_disabled() -> dict[str, Any]:
        return {
            "requested": False,
            "used": False,
            "backend": None,
            "pos_only": True,
            "checkpoint_validated": False,
            "skip_reason": "disabled",
        }

    @staticmethod
    def _unchanged(
        snapshot: MoleculeSnapshot,
        status: str,
        *,
        rejection_reasons: tuple[str, ...] = (),
        warnings: tuple[str, ...] = (),
        diffusion: dict[str, Any] | None = None,
        metrics: dict[str, float | int | bool | str | None] | None = None,
    ) -> Stage4RefinementResult:
        return Stage4RefinementResult(
            refined_snapshot=snapshot,
            accepted=False,
            status=status,
            metrics=dict(metrics or {}),
            diffusion=dict(diffusion or {}),
            rejection_reasons=rejection_reasons,
            warnings=warnings,
        )


__all__ = [
    "PocketGeometry",
    "Stage4RefinementConfig",
    "Stage4RefinementResult",
    "Stage4StructureRefiner",
    "TargetDiffRefinementBackend",
]
