from __future__ import annotations

import pytest

from molego.utils.paths import require_registered_experiment


def _registry(tmp_path, rows: str):
    path = tmp_path / "registry.csv"
    path.write_text("experiment_id,status\n" + rows, encoding="utf-8")
    return path


def test_registered_experiment_requires_one_planned_or_running_row(tmp_path):
    path = _registry(tmp_path, "EXP-123,planned\n")

    assert require_registered_experiment(
        "exp-123", registry_path=path
    )["status"] == "planned"


def test_registered_experiment_rejects_missing_or_completed_row(tmp_path):
    path = _registry(tmp_path, "EXP-123,completed\n")

    with pytest.raises(ValueError, match="not runnable"):
        require_registered_experiment("EXP-123", registry_path=path)
    with pytest.raises(ValueError, match="found 0"):
        require_registered_experiment("EXP-124", registry_path=path)
