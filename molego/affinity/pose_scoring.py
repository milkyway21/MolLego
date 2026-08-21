"""Pose-scoring abstraction for frozen-coordinate MoLego evaluations."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from pathlib import Path
import time
from typing import Any, Callable, Sequence


class ScoringMode(str, Enum):
    FIXED_SCORE = "FIXED_SCORE"
    REDOCK = "REDOCK"


class ScoringStatus(str, Enum):
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    BACKEND_UNAVAILABLE = "BACKEND_UNAVAILABLE"


@dataclass(frozen=True)
class FrozenScoringBox:
    center: tuple[float, float, float]
    size: tuple[float, float, float]

    def __post_init__(self) -> None:
        if len(self.center) != 3 or len(self.size) != 3:
            raise ValueError("scoring box center and size require 3 values")
        if not all(math.isfinite(float(value)) for value in (*self.center, *self.size)):
            raise ValueError("scoring box values must be finite")
        if any(float(value) <= 0 for value in self.size):
            raise ValueError("scoring box size values must be positive")

    def contains(self, coordinates: Sequence[Sequence[float]]) -> bool:
        half = tuple(value / 2.0 for value in self.size)
        return all(
            len(coord) == 3
            and all(
                math.isfinite(float(coord[axis]))
                and abs(float(coord[axis]) - self.center[axis]) <= half[axis]
                for axis in range(3)
            )
            for coord in coordinates
        )


def frozen_box_from_coordinates(
    coordinates: Sequence[Sequence[float]],
    *,
    padding: float = 12.0,
    minimum_size: float = 20.0,
) -> FrozenScoringBox:
    """Build the once-per-episode box from reference ligand coordinates."""

    if not coordinates:
        raise ValueError("reference coordinates are required")
    if padding <= 0 or minimum_size <= 0:
        raise ValueError("box padding and minimum size must be positive")
    axes = tuple(tuple(float(coord[axis]) for coord in coordinates) for axis in range(3))
    center = tuple((min(axis) + max(axis)) / 2.0 for axis in axes)
    size = tuple(max(minimum_size, max(axis) - min(axis) + padding) for axis in axes)
    return FrozenScoringBox(center=center, size=size)


@dataclass(frozen=True)
class PoseScoringRequest:
    receptor_pdbqt: Path
    ligand_pdbqt: Path
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    ligand_coordinates: tuple[tuple[float, float, float], ...]
    mode: ScoringMode = ScoringMode.FIXED_SCORE

    @property
    def box(self) -> FrozenScoringBox:
        return FrozenScoringBox(self.center, self.size)


@dataclass(frozen=True)
class PoseScoringResult:
    backend: str
    backend_version: str
    mode: ScoringMode
    status: ScoringStatus
    score: float | None = None
    raw_components: tuple[float, ...] = ()
    duration_ms: float = 0.0
    artifact_refs: tuple[str, ...] = ()
    error_code: str | None = None
    error_message: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "backend_version": self.backend_version,
            "mode": self.mode.value,
            "status": self.status.value,
            "score": self.score,
            "raw_components": list(self.raw_components),
            "duration_ms": self.duration_ms,
            "artifact_refs": list(self.artifact_refs),
            "error_code": self.error_code,
            "error_message": self.error_message,
            "metadata": self.metadata,
        }


class VinaFixedPoseBackend:
    """Use only :meth:`vina.Vina.score` on the supplied frozen pose."""

    name = "vina_fixed"

    def __init__(self, vina_factory: Callable[..., Any] | None = None) -> None:
        self._vina_factory = vina_factory

    def score(self, request: PoseScoringRequest) -> PoseScoringResult:
        started = time.perf_counter()
        if request.mode is not ScoringMode.FIXED_SCORE:
            return self._failure(
                request, started, "MODE_UNSUPPORTED",
                "vina_fixed accepts FIXED_SCORE only",
            )
        if not request.receptor_pdbqt.is_file() or not request.ligand_pdbqt.is_file():
            return self._failure(
                request, started, "PDBQT_MISSING", "receptor or ligand PDBQT is missing"
            )
        if not request.ligand_coordinates or not request.box.contains(
            request.ligand_coordinates
        ):
            return self._failure(
                request,
                started,
                "POSE_OUTSIDE_FROZEN_BOX",
                "candidate coordinates leave the frozen scoring box",
            )
        try:
            factory = self._vina_factory
            if factory is None:
                from vina import Vina  # type: ignore[import-not-found]

                factory = Vina
            engine = factory(sf_name="vina", verbosity=0)
            engine.set_receptor(str(request.receptor_pdbqt))
            engine.compute_vina_maps(
                center=list(request.center), box_size=list(request.size)
            )
            engine.set_ligand_from_file(str(request.ligand_pdbqt))
            raw = tuple(float(value) for value in engine.score())
            if not raw or not math.isfinite(raw[0]):
                raise ValueError("Vina returned no finite total score")
            version = self._version()
            return PoseScoringResult(
                backend=self.name,
                backend_version=version,
                mode=request.mode,
                status=ScoringStatus.SUCCESS,
                score=raw[0],
                raw_components=raw,
                duration_ms=(time.perf_counter() - started) * 1_000.0,
                artifact_refs=(
                    str(request.receptor_pdbqt), str(request.ligand_pdbqt)
                ),
                metadata={"pose_policy": "fixed_coordinates_score_only"},
            )
        except (ImportError, ModuleNotFoundError) as exc:
            return PoseScoringResult(
                backend=self.name,
                backend_version="unavailable",
                mode=request.mode,
                status=ScoringStatus.BACKEND_UNAVAILABLE,
                duration_ms=(time.perf_counter() - started) * 1_000.0,
                error_code="BACKEND_UNAVAILABLE",
                error_message=str(exc),
            )
        except Exception as exc:
            return self._failure(request, started, "VINA_SCORE_FAILED", str(exc))

    @staticmethod
    def _version() -> str:
        try:
            from importlib.metadata import version

            return version("vina")
        except Exception:
            return "unknown"

    def _failure(
        self,
        request: PoseScoringRequest,
        started: float,
        code: str,
        message: str,
    ) -> PoseScoringResult:
        return PoseScoringResult(
            backend=self.name,
            backend_version=self._version(),
            mode=request.mode,
            status=ScoringStatus.FAILED,
            duration_ms=(time.perf_counter() - started) * 1_000.0,
            error_code=code,
            error_message=message[:1_000],
        )


class GlideSPBackend:
    """Reserved interface; it deliberately never falls back to Vina."""

    name = "glide_sp"

    def score(self, request: PoseScoringRequest) -> PoseScoringResult:
        return PoseScoringResult(
            backend=self.name,
            backend_version="unavailable",
            mode=request.mode,
            status=ScoringStatus.BACKEND_UNAVAILABLE,
            error_code="BACKEND_UNAVAILABLE",
            error_message="Glide SP integration is not configured",
        )


def make_pose_scoring_backend(name: str):
    """Resolve a configured scorer without silent fallback."""

    if name == "vina_fixed":
        return VinaFixedPoseBackend()
    if name == "glide_sp":
        return GlideSPBackend()
    raise ValueError(f"unsupported pose scoring backend: {name}")
