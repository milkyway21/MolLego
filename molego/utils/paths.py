"""Project path helpers for experiment-aware run directories."""

from __future__ import annotations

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


def default_data_dir() -> Path:
    """Canonical PDBbind raw data location."""
    return project_root() / "data" / "raw" / "pdbbind"
