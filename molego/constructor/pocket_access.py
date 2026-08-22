"""Conservative geometric pocket-entry checks for AllAI side-chain growth.

The checker is intentionally deterministic and model-free.  It does not claim
to reproduce an unbinding/association trajectory; it rejects a proposed
side-chain when a straight, collision-free ingress corridor cannot be found.
The final whole-ligand VDW check remains a separate gate in the AllAI pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
from rdkit import Chem

from .structure_refiner import PocketGeometry


@dataclass(frozen=True, slots=True)
class PocketAccessibilityReport:
    """Result of the deterministic side-chain ingress sweep."""

    status: str
    reason_code: str | None
    attachment_atom: int | None
    entry_axis: tuple[float, float, float] | None
    sample_count: int
    blocked_at_distance_A: float | None
    minimum_clearance_A: float | None
    minimum_vdw_ratio: float | None
    blocking_pocket_atom_index: int | None
    blocking_residue: str | None
    step_A: float
    max_distance_A: float
    vdw_ratio_threshold: float
    clearance_threshold_A: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reason_code": self.reason_code,
            "attachment_atom": self.attachment_atom,
            "entry_axis": (
                list(self.entry_axis) if self.entry_axis is not None else None
            ),
            "sample_count": self.sample_count,
            "blocked_at_distance_A": self.blocked_at_distance_A,
            "minimum_clearance_A": self.minimum_clearance_A,
            "minimum_vdw_ratio": self.minimum_vdw_ratio,
            "blocking_pocket_atom_index": self.blocking_pocket_atom_index,
            "blocking_residue": self.blocking_residue,
            "step_A": self.step_A,
            "max_distance_A": self.max_distance_A,
            "vdw_ratio_threshold": self.vdw_ratio_threshold,
            "clearance_threshold_A": self.clearance_threshold_A,
        }


def _unit_vector(value: Sequence[float] | None) -> np.ndarray | None:
    if value is None or len(value) != 3:
        return None
    vector = np.asarray(tuple(float(item) for item in value), dtype=float)
    if not np.isfinite(vector).all():
        return None
    norm = float(np.linalg.norm(vector))
    if norm <= 1.0e-8:
        return None
    return vector / norm


def _vdw_radii(atom_numbers: Sequence[int]) -> np.ndarray:
    table = Chem.GetPeriodicTable()
    return np.asarray(
        [table.GetRvdw(int(number)) for number in atom_numbers], dtype=float
    )


def _blocked_sample(
    ligand_numbers: Sequence[int],
    ligand_coordinates: np.ndarray,
    pocket: PocketGeometry,
    *,
    ratio_threshold: float,
    clearance_threshold: float,
) -> tuple[bool, float, float, int | None]:
    """Return whether one fragment pose violates the conservative corridor."""

    pocket_coordinates = np.asarray(pocket.coordinates, dtype=float)
    if len(pocket_coordinates) == 0 or len(ligand_coordinates) == 0:
        return False, math.inf, math.inf, None
    ligand_radii = _vdw_radii(ligand_numbers)
    pocket_radii = _vdw_radii(pocket.atom_numbers)
    distances = np.linalg.norm(
        ligand_coordinates[:, None, :] - pocket_coordinates[None, :, :], axis=2
    )
    sums = ligand_radii[:, None] + pocket_radii[None, :]
    ratios = distances / sums
    clearances = distances - sums
    flat_index = int(np.argmin(clearances))
    ligand_index, pocket_index = np.unravel_index(flat_index, clearances.shape)
    minimum_clearance = float(clearances[ligand_index, pocket_index])
    minimum_ratio = float(ratios.min())
    blocked = bool(
        minimum_ratio < ratio_threshold
        or minimum_clearance < clearance_threshold
    )
    return blocked, minimum_clearance, minimum_ratio, (
        int(pocket_index) if blocked else None
    )


def check_sidechain_ingress(
    *,
    ligand_atom_numbers: Sequence[int],
    ligand_coordinates: Sequence[Sequence[float]],
    pocket: PocketGeometry,
    parent_atom_count: int,
    attachment_atom: int | None,
    placement_direction: Sequence[float] | None,
    step_A: float = 0.50,
    max_distance_A: float = 6.00,
    ratio_threshold: float = 0.75,
    clearance_threshold_A: float = 0.30,
) -> PocketAccessibilityReport:
    """Check a straight outward sweep for newly added side-chain atoms.

    The parent scaffold is kept fixed.  At each sample, only atoms appended
    after ``parent_atom_count`` are swept against the protein pocket.  The
    final full-ligand clash check is deliberately left to
    :func:`pocket_clash_metrics` so this report can explain whether a failure
    is an ingress failure or a final-pose failure.
    """

    if step_A <= 0 or max_distance_A < 0:
        raise ValueError("step_A must be positive and max_distance_A non-negative")
    if ratio_threshold <= 0 or clearance_threshold_A < 0:
        raise ValueError("ingress thresholds are invalid")
    coordinates = np.asarray(ligand_coordinates, dtype=float)
    if coordinates.shape != (len(ligand_atom_numbers), 3):
        raise ValueError("ligand coordinates must have shape (N, 3)")
    if not np.isfinite(coordinates).all():
        raise ValueError("ligand coordinates must be finite")
    if parent_atom_count < 0 or parent_atom_count > len(ligand_atom_numbers):
        raise ValueError("parent_atom_count is outside the ligand atom range")

    added_indices = np.arange(parent_atom_count, len(ligand_atom_numbers))
    if len(added_indices) == 0:
        return PocketAccessibilityReport(
            status="REJECT",
            reason_code="SIDECHAIN_INGRESS_GEOMETRY_UNAVAILABLE",
            attachment_atom=attachment_atom,
            entry_axis=None,
            sample_count=0,
            blocked_at_distance_A=None,
            minimum_clearance_A=None,
            minimum_vdw_ratio=None,
            blocking_pocket_atom_index=None,
            blocking_residue=None,
            step_A=float(step_A),
            max_distance_A=float(max_distance_A),
            vdw_ratio_threshold=float(ratio_threshold),
            clearance_threshold_A=float(clearance_threshold_A),
        )

    axis = _unit_vector(placement_direction)
    if axis is None and attachment_atom is not None:
        if not 0 <= attachment_atom < parent_atom_count:
            axis = None
        else:
            centroid = coordinates[added_indices].mean(axis=0)
            axis = _unit_vector(centroid - coordinates[attachment_atom])
    if axis is None:
        return PocketAccessibilityReport(
            status="REJECT",
            reason_code="SIDECHAIN_INGRESS_GEOMETRY_UNAVAILABLE",
            attachment_atom=attachment_atom,
            entry_axis=None,
            sample_count=0,
            blocked_at_distance_A=None,
            minimum_clearance_A=None,
            minimum_vdw_ratio=None,
            blocking_pocket_atom_index=None,
            blocking_residue=None,
            step_A=float(step_A),
            max_distance_A=float(max_distance_A),
            vdw_ratio_threshold=float(ratio_threshold),
            clearance_threshold_A=float(clearance_threshold_A),
        )

    pocket_coordinates = np.asarray(pocket.coordinates, dtype=float)
    if len(pocket_coordinates) == 0:
        return PocketAccessibilityReport(
            status="REJECT",
            reason_code="SIDECHAIN_INGRESS_GEOMETRY_UNAVAILABLE",
            attachment_atom=attachment_atom,
            entry_axis=tuple(float(item) for item in axis),
            sample_count=0,
            blocked_at_distance_A=None,
            minimum_clearance_A=None,
            minimum_vdw_ratio=None,
            blocking_pocket_atom_index=None,
            blocking_residue=None,
            step_A=float(step_A),
            max_distance_A=float(max_distance_A),
            vdw_ratio_threshold=float(ratio_threshold),
            clearance_threshold_A=float(clearance_threshold_A),
        )

    # ``axis`` points from the attachment into the proposed fragment.  The
    # ingress sweep starts at the final pose and moves in the opposite
    # direction, from the pocket towards the exterior.
    outward = -axis
    minimum_clearance = math.inf
    minimum_ratio = math.inf
    sample_count = 0
    for step_index in range(int(math.floor(max_distance_A / step_A)) + 1):
        distance_A = min(float(step_index * step_A), float(max_distance_A))
        translated = coordinates[added_indices] + outward * distance_A
        sample_count += 1
        blocked, clearance, ratio, blocking_atom = _blocked_sample(
            tuple(ligand_atom_numbers[index] for index in added_indices),
            translated,
            pocket,
            ratio_threshold=ratio_threshold,
            clearance_threshold=clearance_threshold_A,
        )
        minimum_clearance = min(minimum_clearance, clearance)
        minimum_ratio = min(minimum_ratio, ratio)
        if blocked:
            return PocketAccessibilityReport(
                status="REJECT",
                reason_code="SIDECHAIN_INGRESS_BLOCKED",
                attachment_atom=attachment_atom,
                entry_axis=tuple(float(item) for item in axis),
                sample_count=sample_count,
                blocked_at_distance_A=distance_A,
                minimum_clearance_A=float(minimum_clearance),
                minimum_vdw_ratio=float(minimum_ratio),
                blocking_pocket_atom_index=blocking_atom,
                blocking_residue=(
                    pocket.residue_ids[blocking_atom]
                    if blocking_atom is not None
                    and pocket.residue_ids
                    and blocking_atom < len(pocket.residue_ids)
                    else None
                ),
                step_A=float(step_A),
                max_distance_A=float(max_distance_A),
                vdw_ratio_threshold=float(ratio_threshold),
                clearance_threshold_A=float(clearance_threshold_A),
            )
    return PocketAccessibilityReport(
        status="PASS",
        reason_code=None,
        attachment_atom=attachment_atom,
        entry_axis=tuple(float(item) for item in axis),
        sample_count=sample_count,
        blocked_at_distance_A=None,
        minimum_clearance_A=(
            float(minimum_clearance) if math.isfinite(minimum_clearance) else None
        ),
        minimum_vdw_ratio=(
            float(minimum_ratio) if math.isfinite(minimum_ratio) else None
        ),
        blocking_pocket_atom_index=None,
        blocking_residue=None,
        step_A=float(step_A),
        max_distance_A=float(max_distance_A),
        vdw_ratio_threshold=float(ratio_threshold),
        clearance_threshold_A=float(clearance_threshold_A),
    )


@dataclass(frozen=True, slots=True)
class PocketIngressGeometry:
    """Reusable policy object for the conservative side-chain ingress sweep."""

    step_A: float = 0.50
    max_distance_A: float = 6.00
    vdw_ratio_threshold: float = 0.75
    clearance_threshold_A: float = 0.30

    def __post_init__(self) -> None:
        if self.step_A <= 0:
            raise ValueError("step_A must be positive")
        if self.max_distance_A < 0:
            raise ValueError("max_distance_A cannot be negative")
        if self.vdw_ratio_threshold <= 0:
            raise ValueError("vdw_ratio_threshold must be positive")
        if self.clearance_threshold_A < 0:
            raise ValueError("clearance_threshold_A cannot be negative")

    def check(self, **kwargs: Any) -> PocketAccessibilityReport:
        """Evaluate one final candidate pose under this ingress policy."""

        parameters = dict(kwargs)
        parameters.update({
            "step_A": self.step_A,
            "max_distance_A": self.max_distance_A,
            "ratio_threshold": self.vdw_ratio_threshold,
            "clearance_threshold_A": self.clearance_threshold_A,
        })
        return check_sidechain_ingress(**parameters)

    evaluate = check


__all__ = [
    "PocketAccessibilityReport",
    "PocketIngressGeometry",
    "check_sidechain_ingress",
]
