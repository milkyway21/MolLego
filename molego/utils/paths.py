"""Project path helpers for experiment-aware run directories."""

from __future__ import annotations

import csv
import os
import re
from pathlib import Path

_EXP_ID_RE = re.compile(r"^EXP-\d{3}$")


def project_root() -> Path:
    """Return repository root (parent of ``molego/``)."""
    return Path(__file__).resolve().parent.parent.parent


def resolve_run_dir(exp_id: str | None = None, *, create: bool = False) -> Path:
    """Resolve a run directory under ``results/``.

    - Formal experiment: ``results/EXP-XXX`` when ``exp_id`` is ``EXP-XXX``
      or env ``MOLEGO_EXP_ID`` is set.
    - Local debug: ``results/local_dev``.
    """
    root = project_root()
    eid = exp_id or os.environ.get("MOLEGO_EXP_ID")
    if eid:
        eid = eid.strip().upper()
        if not _EXP_ID_RE.match(eid):
            raise ValueError(f"Invalid exp_id {eid!r}; expected form EXP-XXX")
        run_dir = root / "results" / eid
    else:
        run_dir = root / "results" / "local_dev"

    if create:
        for sub in ("checkpoints", "logs", "figures"):
            (run_dir / sub).mkdir(parents=True, exist_ok=True)
    return run_dir


def resolve_checkpoint_dir(exp_id: str | None = None, *, create: bool = True) -> Path:
    """Return ``results/.../checkpoints``."""
    path = resolve_run_dir(exp_id, create=create) / "checkpoints"
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_log_dir(exp_id: str | None = None, *, create: bool = True) -> Path:
    """Return ``results/.../logs``."""
    path = resolve_run_dir(exp_id, create=create) / "logs"
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def require_registered_experiment(
    exp_id: str,
    *,
    registry_path: str | Path | None = None,
    allowed_statuses: tuple[str, ...] = ("planned", "running"),
) -> dict[str, str]:
    """Return one runnable registry row or fail before creating run artifacts."""

    normalized = exp_id.strip().upper()
    if not _EXP_ID_RE.match(normalized):
        raise ValueError(f"Invalid exp_id {exp_id!r}; expected form EXP-XXX")
    path = (
        Path(registry_path)
        if registry_path is not None
        else project_root() / "experiments" / "registry.csv"
    )
    with path.open(newline="", encoding="utf-8") as handle:
        matches = [
            dict(row)
            for row in csv.DictReader(handle)
            if row.get("experiment_id", "").strip().upper() == normalized
        ]
    if len(matches) != 1:
        raise ValueError(
            f"{normalized} must have exactly one registry row; found {len(matches)}"
        )
    status = matches[0].get("status", "").strip().lower()
    if status not in allowed_statuses:
        raise ValueError(
            f"{normalized} status {status!r} is not runnable; use a new planned EXP"
        )
    return matches[0]


def default_data_dir() -> Path:
    """Canonical PDBbind raw data location."""
    return project_root() / "data" / "raw" / "pdbbind"
