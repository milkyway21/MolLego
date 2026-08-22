"""Stage 4 terminal conformer rationalization.

This module deliberately separates coordinate proposal from chemical-energy
relaxation.  A validated TargetDiff-compatible backend may propose coordinates,
but it is restricted to ``pos_only`` operation.  RDKit then performs a restrained
MMFF94s (or UFF fallback) minimization while the molecular graph remains fixed.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import permutations, product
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
    residue_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(self.atom_numbers) != len(self.coordinates):
            raise ValueError("pocket atom numbers and coordinates must match")
        if self.features and len(self.features) != len(self.atom_numbers):
            raise ValueError("pocket features and atoms must match")
        if self.residue_ids and len(self.residue_ids) != len(self.atom_numbers):
            raise ValueError("pocket residue ids and atoms must match")
        if any(number <= 0 for number in self.atom_numbers):
            raise ValueError("pocket atomic numbers must be positive")
        coordinates = np.asarray(self.coordinates, dtype=float)
        if coordinates.size and (
            coordinates.shape != (len(self.atom_numbers), 3)
            or not np.isfinite(coordinates).all()
        ):
            raise ValueError("pocket coordinates must be finite (N, 3) values")


def pocket_clash_metrics(
    ligand_atom_numbers: Sequence[int],
    ligand_coordinates: Sequence[Sequence[float]],
    pocket: PocketGeometry,
    *,
    ratio_threshold: float = 0.75,
) -> dict[str, float | int | None]:
    """Measure protein-ligand VDW overlap for one fixed heavy-atom pose."""
    if ratio_threshold <= 0 or not math.isfinite(ratio_threshold):
        raise ValueError("ratio_threshold must be finite and positive")
    ligand_positions = np.asarray(ligand_coordinates, dtype=float)
    if ligand_positions.shape != (len(ligand_atom_numbers), 3):
        raise ValueError("ligand coordinates must be finite (N, 3) values")
    if not np.isfinite(ligand_positions).all():
        raise ValueError("ligand coordinates must be finite (N, 3) values")
    if not ligand_atom_numbers or not pocket.atom_numbers:
        return {
            "clash_count": 0,
            "min_vdw_ratio": None,
            "overlap_penalty": 0.0,
            "ratio_threshold": float(ratio_threshold),
        }
    table = Chem.GetPeriodicTable()
    ligand_radii = np.asarray(
        [table.GetRvdw(int(number)) for number in ligand_atom_numbers], dtype=float
    )
    pocket_radii = np.asarray(
        [table.GetRvdw(int(number)) for number in pocket.atom_numbers], dtype=float
    )
    pocket_positions = np.asarray(pocket.coordinates, dtype=float)
    distances = np.linalg.norm(
        ligand_positions[:, None, :] - pocket_positions[None, :, :], axis=2
    )
    ratios = distances / (ligand_radii[:, None] + pocket_radii[None, :])
    overlaps = np.maximum(0.0, ratio_threshold - ratios)
    return {
        "clash_count": int(np.count_nonzero(overlaps > 0.0)),
        "min_vdw_ratio": float(ratios.min()),
        "overlap_penalty": float(np.square(overlaps).sum()),
        "ratio_threshold": float(ratio_threshold),
    }


def _principal_axes(coordinates: np.ndarray) -> np.ndarray:
    centered = coordinates - coordinates.mean(axis=0)
    if len(coordinates) < 2 or np.linalg.norm(centered) <= 1.0e-12:
        return np.eye(3, dtype=float)
    _, _, right = np.linalg.svd(centered, full_matrices=False)
    axes = right.T
    if np.linalg.det(axes) < 0:
        axes[:, -1] *= -1.0
    return axes


def _proper_axis_mappings() -> tuple[np.ndarray, ...]:
    matrices: list[np.ndarray] = []
    for order in permutations(range(3)):
        for signs in product((-1.0, 1.0), repeat=3):
            matrix = np.zeros((3, 3), dtype=float)
            for row, column in enumerate(order):
                matrix[row, column] = signs[row]
            if np.linalg.det(matrix) > 0.5:
                matrices.append(matrix)
    return tuple(matrices)


def resolve_initial_rigid_pose(
    snapshot: MoleculeSnapshot,
    pocket: PocketGeometry,
    reference_coordinates: Sequence[Sequence[float]],
    *,
    ratio_threshold: float = 0.75,
) -> tuple[MoleculeSnapshot, dict[str, Any]]:
    """Rotate a first scaffold onto reference pose axes to minimize clashes."""
    positions = np.asarray(snapshot.coordinates, dtype=float)
    reference = np.asarray(reference_coordinates, dtype=float)
    before = pocket_clash_metrics(
        snapshot.atom_numbers,
        snapshot.coordinates,
        pocket,
        ratio_threshold=ratio_threshold,
    )
    if (
        positions.shape != (len(snapshot.atom_numbers), 3)
        or reference.ndim != 2
        or reference.shape[1:] != (3,)
        or len(positions) < 2
        or len(reference) < 2
    ):
        return snapshot, {
            "adjusted": False,
            "strategy": "reference_principal_axes_24",
            "before": before,
            "after": before,
            "candidate_orientations": 1,
        }
    centroid = positions.mean(axis=0)
    centered = positions - centroid
    ligand_axes = _principal_axes(positions)
    reference_axes = _principal_axes(reference)
    candidates: list[np.ndarray] = [positions.copy()]
    for mapping in _proper_axis_mappings():
        rotation = reference_axes @ mapping @ ligand_axes.T
        candidates.append(centered @ rotation.T + centroid)

    def rank(candidate: np.ndarray) -> tuple[int, float, float]:
        metrics = pocket_clash_metrics(
            snapshot.atom_numbers,
            candidate,
            pocket,
            ratio_threshold=ratio_threshold,
        )
        rmsd = float(np.sqrt(np.mean(np.square(candidate - positions).sum(axis=1))))
        return (
            int(metrics["clash_count"]),
            float(metrics["overlap_penalty"]),
            rmsd,
        )

    best_index, best_positions = min(
        enumerate(candidates), key=lambda item: rank(item[1])
    )
    after = pocket_clash_metrics(
        snapshot.atom_numbers,
        best_positions,
        pocket,
        ratio_threshold=ratio_threshold,
    )
    adjusted = best_index != 0 and rank(best_positions) < rank(positions)
    resolved = (
        replace(
            snapshot,
            coordinates=tuple(
                tuple(float(value) for value in row) for row in best_positions
            ),
        )
        if adjusted
        else snapshot
    )
    return resolved, {
        "adjusted": adjusted,
        "strategy": "reference_principal_axes_24",
        "before": before,
        "after": after,
        "candidate_orientations": len(candidates),
        "selected_orientation": int(best_index),
    }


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

    def repair_growth(
        self,
        snapshot: MoleculeSnapshot,
        *,
        fixed_atom_count: int,
    ) -> Stage4RefinementResult:
        """Relax only newly added atoms while keeping the placed parent exact."""

        heavy_count = len(snapshot.atom_numbers)
        if not 0 < fixed_atom_count < heavy_count:
            raise ValueError("fixed_atom_count must identify a non-empty proper prefix")
        try:
            mol = self._molecule_with_coordinates(snapshot)
            input_positions = self._heavy_positions(mol)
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
            for atom_index in range(fixed_atom_count):
                optimizer.AddFixedPoint(atom_index)
            status_code = optimizer.Minimize(
                self.config.max_iterations,
                self.config.force_tolerance,
                self.config.energy_tolerance,
            )
            optimized_energy_after = float(factory().CalcEnergy())
            optimized_positions = np.asarray(
                [
                    list(work.GetConformer().GetAtomPosition(index))
                    for index in range(heavy_count)
                ],
                dtype=float,
            )
        except Exception:
            return self._unchanged(
                snapshot,
                "growth_repair_failed",
                rejection_reasons=("force_field_optimization_failed",),
                diffusion={
                    **self._diffusion_disabled(),
                    "skip_reason": "growth_repair_force_field_only",
                },
            )

        # Fixed points should be bitwise stable in RDKit, but explicitly restore
        # the authoritative parent coordinates before reporting or validating.
        optimized_positions[:fixed_atom_count] = input_positions[:fixed_atom_count]
        output_positions = optimized_positions.copy()
        energy_after = optimized_energy_after
        optimization_fraction = 1.0

        def safety_metrics(positions: np.ndarray):
            rmsd = self._direct_rmsd(input_positions, positions)
            stereo = self._stereochemistry_preserved(mol, positions)
            clashes = self._clash_metrics(snapshot.atom_numbers, positions)
            return rmsd, stereo, clashes

        clash_before = self._clash_metrics(snapshot.atom_numbers, input_positions)
        raw_rmsd, raw_stereo, raw_clash_after = safety_metrics(output_positions)
        raw_is_safe = (
            raw_rmsd <= self.config.max_heavy_atom_rmsd
            and raw_stereo[0]
            and not self._clashes_worsened(clash_before, raw_clash_after)
        )
        if not raw_is_safe:
            # Backtrack only the new atoms along the deterministic optimization
            # path.  This preserves the exact parent pose while finding the
            # furthest low-energy point that does not worsen protein clashes or
            # stereochemistry.
            for step in range(9, 0, -1):
                fraction = step / 10.0
                candidate_positions = input_positions.copy()
                candidate_positions[fixed_atom_count:] = (
                    input_positions[fixed_atom_count:]
                    + fraction
                    * (
                        optimized_positions[fixed_atom_count:]
                        - input_positions[fixed_atom_count:]
                    )
                )
                candidate_rmsd, candidate_stereo, candidate_clashes = (
                    safety_metrics(candidate_positions)
                )
                if (
                    candidate_rmsd > self.config.max_heavy_atom_rmsd
                    or not candidate_stereo[0]
                    or self._clashes_worsened(clash_before, candidate_clashes)
                ):
                    continue
                candidate_work = Chem.Mol(work)
                candidate_conformer = candidate_work.GetConformer()
                for index, coordinate in enumerate(candidate_positions):
                    candidate_conformer.SetAtomPosition(index, coordinate)
                candidate_factory = self._force_field_factory(
                    candidate_work, force_field_name
                )
                if candidate_factory is None:
                    continue
                candidate_energy = float(candidate_factory().CalcEnergy())
                if (
                    not math.isfinite(candidate_energy)
                    or candidate_energy
                    > energy_before + self.config.energy_acceptance_tolerance
                ):
                    continue
                output_positions = candidate_positions
                energy_after = candidate_energy
                optimization_fraction = fraction
                break

        converged = status_code == 0
        pose_rmsd = self._direct_rmsd(input_positions, output_positions)
        max_new_displacement = float(
            np.linalg.norm(
                output_positions[fixed_atom_count:]
                - input_positions[fixed_atom_count:],
                axis=1,
            ).max(initial=0.0)
        )
        stereo_preserved, stereocenter_count, stereobond_count = self._stereochemistry_preserved(
            mol, output_positions
        )
        clash_after = self._clash_metrics(snapshot.atom_numbers, output_positions)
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
            "force_field": force_field_name,
            "force_field_status_code": status_code,
            "force_field_converged": converged,
            "energy_before_kcal_mol": energy_before,
            "energy_after_kcal_mol": energy_after,
            "energy_delta_kcal_mol": energy_after - energy_before,
            "optimized_energy_after_kcal_mol": optimized_energy_after,
            "optimization_fraction": optimization_fraction,
            "backtracked_for_safety": optimization_fraction < 1.0,
            "heavy_atom_rmsd_angstrom": pose_rmsd,
            "max_new_atom_displacement_angstrom": max_new_displacement,
            "fixed_parent_atoms": fixed_atom_count,
            "parent_coordinates_preserved": True,
            "pocket_clash_count_before": clash_before[0],
            "pocket_clash_count_after": clash_after[0],
            "min_protein_ligand_vdw_ratio_before": clash_before[1],
            "min_protein_ligand_vdw_ratio_after": clash_after[1],
            "topology_preserved": True,
            "stereochemistry_preserved": stereo_preserved,
            "specified_stereocenters": stereocenter_count,
            "specified_stereobonds": stereobond_count,
        }
        diffusion = {
            **self._diffusion_disabled(),
            "skip_reason": "growth_repair_force_field_only",
        }
        if reasons:
            return self._unchanged(
                snapshot,
                "retained_input",
                rejection_reasons=tuple(reasons),
                diffusion=diffusion,
                metrics=metrics,
            )
        repaired = replace(
            snapshot,
            coordinates=tuple(
                tuple(float(value) for value in row) for row in output_positions
            ),
        )
        return Stage4RefinementResult(
            refined_snapshot=repaired,
            accepted=True,
            status="growth_repaired",
            metrics=metrics,
            diffusion=diffusion,
        )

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
