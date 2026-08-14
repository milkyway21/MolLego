"""Architect model/backend configuration boundary tests."""

from __future__ import annotations

import pytest

from molego.planner.architect import ArchitectPlanner
from molego.planner.factory import (
    build_stage2_model,
    normalize_stage2_configuration,
)
from molego.planner.molecular_planner import MolecularPlanner


def test_stage2_factory_builds_architect_with_runtime_vocabulary() -> None:
    bundle = build_stage2_model({
        "name": "architect",
        "official_checkpoint_path": None,
        "checkpoint_strict": True,
        "model": {
            "stage1_dim": 16,
            "memory_dim": 8,
            "decoder_dim": 32,
            "num_layers": 1,
            "num_heads": 4,
            "ffn_dim": 128,
        },
    })

    assert bundle.architecture == "architect"
    assert isinstance(bundle.model, ArchitectPlanner)
    assert bundle.vocabulary is not None
    assert bundle.model.vocab_size == len(bundle.vocabulary)
    assert bundle.backbone_report is None


def test_stage2_factory_keeps_legacy_ar_available() -> None:
    bundle = build_stage2_model(
        {"name": "legacy_ar"},
        legacy_model_config={
            "hidden_dim": 32,
            "vocab_size": 100,
            "num_layers": 1,
            "num_heads": 4,
            "max_atoms": 8,
            "max_steps": 4,
        },
    )

    assert bundle.architecture == "legacy_ar"
    assert isinstance(bundle.model, MolecularPlanner)


def test_old_tamgen_backend_config_migrates_with_warning() -> None:
    config = {
        "planner_backend": {
            "name": "tamgen_ar",
            "checkpoint_path": "official.pt",
            "checkpoint_strict": True,
            "model": {"decoder_dim": 768},
        }
    }

    with pytest.warns(DeprecationWarning, match="tamgen_ar"):
        normalized = normalize_stage2_configuration(config)

    assert normalized["planner_backend"]["name"] == "local_ar"
    assert normalized["stage2_model"] == {
        "name": "architect",
        "official_checkpoint_path": "official.pt",
        "checkpoint_strict": True,
        "model": {"decoder_dim": 768},
    }


def test_old_tamgen_model_only_fields_are_not_forwarded_to_architect() -> None:
    with pytest.warns(DeprecationWarning, match="tamgen_ar"):
        normalized = normalize_stage2_configuration({
            "planner_backend": {
                "name": "tamgen_ar",
                "checkpoint_path": None,
                "model": {
                    "stage1_dim": 16,
                    "memory_dim": 8,
                    "decoder_dim": 32,
                    "vocab_size": 200,
                    "num_layers": 1,
                    "num_heads": 4,
                    "ffn_dim": 128,
                    "max_atoms": 30,
                },
            }
        })

    assert "vocab_size" not in normalized["stage2_model"]["model"]
    assert "max_atoms" not in normalized["stage2_model"]["model"]
    assert build_stage2_model(normalized["stage2_model"]).architecture == "architect"
