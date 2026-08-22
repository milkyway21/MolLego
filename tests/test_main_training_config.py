"""Tests for stage-specific CLI training configuration resolution."""

from __future__ import annotations

import json
from types import SimpleNamespace

import torch

import scripts.main as main_module
from scripts.main import (
    _amp_dtype_from_precision,
    _build_evaluation_tools,
    _parse_pdb_pocket,
    _resolve_allai_batch_dir,
    _resolve_stage1_processed_root,
    _stage_training_config,
    load_config,
    preprocess_stage1,
)
from tests.test_pdbbind_dataset import _write_fixture_complex


def test_nested_stage_config_overrides_legacy_training_keys() -> None:
    config = {
        "stage1_epochs": 9,
        "lr": 2e-4,
        "batch_size": 8,
        "stage1": {"epochs": 3, "lr": 5e-5, "batch_size": 2},
    }
    assert _stage_training_config(config, 1) == {
        "epochs": 3,
        "lr": 5e-5,
        "batch_size": 2,
    }


def test_allai_without_exp_id_uses_local_dev_batch_directory() -> None:
    assert _resolve_allai_batch_dir(None, "test0-ten") == (
        main_module.Path("results/local_dev/allai/batches/test0-ten")
    )

def test_stage_config_has_safe_hardware_aware_fallbacks() -> None:
    assert _stage_training_config({}, 1)["batch_size"] == 4
    assert _stage_training_config({}, 2)["batch_size"] == 2
    assert _stage_training_config({}, 3)["batch_size"] == 1


def test_mixed_precision_config_maps_to_actual_autocast_dtype() -> None:
    assert _amp_dtype_from_precision("bf16-mixed") is torch.bfloat16
    assert _amp_dtype_from_precision("16-mixed") is torch.float16


def test_root_hydra_config_composes_model_training_and_data_groups() -> None:
    config = load_config("configs/config.yaml")

    assert config["world_model"]["hidden_dim"] == 512
    assert config["training"]["stage1"]["epochs"] == 50
    assert config["training"]["stage1"]["loss_weights"]["query_xp_utility"] == 0.2
    assert config["training"]["stage1"]["loss_weights"]["query_family"] == 1.0
    assert config["training"]["stage1"]["loss_weights"]["state_satisfaction"] == 1.0
    assert config["data"]["pdbbind_dir"] == "data/raw/pdbbind"
    assert config["data"]["pocket_selection"] == "pocket2mol_residue10"
    assert config["data"]["pocket_cutoff"] == 10.0
    assert config["data"]["max_atoms"] is None
    assert config["data"]["max_pocket_atoms"] == 2048
    assert config["data"]["query_radius"] == 6.0
    assert config["data"]["processed_stage1_dir"] == "data/processed/PD9E98~1"
    assert config["data"]["glide_xp_package"] is None
    assert config["data"]["glide_xp_mapping_radius_A"] == 1.25
    assert config["evaluation"]["tools"]["geometry_constraints"]["required"]
    assert config["design"]["stage4"]["enabled"] is True
    assert config["design"]["stage4"]["targetdiff_enabled"] is False
    assert config["design"]["stage4"]["force_field"] == "MMFF94s"
    assert config["design"]["stage4"]["reference_conformers"] == 50


def test_stage1_processed_root_resolves_only_legacy_raw_default(tmp_path) -> None:
    processed = tmp_path / "processed"
    processed.mkdir()
    (processed / "manifest.jsonl").write_text("", encoding="utf-8")
    config = {"processed_stage1_dir": str(processed)}

    legacy_raw = tmp_path / "data" / "raw" / "pdbbind"
    assert _resolve_stage1_processed_root(legacy_raw, config) == processed

    explicit = tmp_path / "explicit"
    explicit.mkdir()
    (explicit / "manifest.jsonl").write_text("", encoding="utf-8")
    assert _resolve_stage1_processed_root(explicit, config) == explicit

    missing_explicit = tmp_path / "missing"
    assert _resolve_stage1_processed_root(missing_explicit, config) == missing_explicit


def test_pdb_parser_emits_targetdiff_compatible_refinement_features(tmp_path) -> None:
    _write_fixture_complex(tmp_path)
    parsed = _parse_pdb_pocket(
        str(tmp_path / "1abc" / "1abc_protein.pdb")
    )

    assert parsed["atomic_numbers"].tolist() == [7, 8, 6]
    assert parsed["refinement_features"].shape == (3, 27)
    assert parsed["refinement_features"][0, 2].item() == 1.0  # nitrogen
    assert parsed["refinement_features"][0, 6 + 8].item() == 1.0  # LYS
    assert parsed["refinement_features"][:, -1].tolist() == [0.0, 0.0, 0.0]


def test_evaluation_tool_factory_honors_enabled_and_required_flags() -> None:
    tool_config = {
        "rdkit_structure": {"enabled": False, "required": True},
        "rdkit_properties": {"enabled": True, "required": False},
        "geometry_constraints": {"enabled": True, "required": True},
    }

    tools = _build_evaluation_tools(tool_config, constraint_engine=object())

    assert [tool.name for tool in tools] == [
        "rdkit_properties",
        "geometry_constraints",
    ]
    assert [tool.required for tool in tools] == [False, True]


def test_preprocess_stage1_writes_formal_exp_evidence(tmp_path, monkeypatch) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    run_dir = tmp_path / "run"
    _write_fixture_complex(raw_dir)
    monkeypatch.setattr(
        main_module,
        "resolve_run_dir",
        lambda exp_id, create: run_dir,
    )
    args = SimpleNamespace(
        config="configs/config.yaml",
        data_dir=str(raw_dir),
        output_dir=str(processed_dir),
        exp_id="EXP-TEST",
    )

    preprocess_stage1(args)

    evidence = json.loads((run_dir / "preprocess_stage1.json").read_text())
    assert evidence["exp_id"] == "EXP-TEST"
    assert evidence["completed"] is True
    assert evidence["elapsed_sec"] > 0
    assert evidence["summary"]["valid_samples"] == 1
