from __future__ import annotations

import json

import pytest

from scripts.run_allai_provider_conversation_smoke import (
    _configure_credential,
    _normalize_experiment_id,
)


def _config() -> dict:
    return {
        "provider": {
            "api_key_env": "MOLEGO_TEST_PROVIDER_KEY",
            "auth_json_field": "OPENAI_API_KEY",
        }
    }


def test_provider_runner_reads_local_auth_without_returning_secret(tmp_path, monkeypatch):
    monkeypatch.delenv("MOLEGO_TEST_PROVIDER_KEY", raising=False)
    auth = tmp_path / "auth.json"
    auth.write_text(json.dumps({"OPENAI_API_KEY": "local-test-secret"}))

    source = _configure_credential(_config(), str(auth))

    assert source == "local_auth_json"
    assert "secret" not in source


def test_provider_runner_rejects_empty_auth_before_experiment_output(tmp_path, monkeypatch):
    monkeypatch.delenv("MOLEGO_TEST_PROVIDER_KEY", raising=False)
    auth = tmp_path / "auth.json"
    auth.write_text(json.dumps({"OPENAI_API_KEY": None}))

    with pytest.raises(RuntimeError, match="field is unavailable"):
        _configure_credential(_config(), str(auth))


def test_provider_runner_accepts_new_registered_experiment_ids():
    assert _normalize_experiment_id(" exp-019 ") == "EXP-019"
    with pytest.raises(ValueError, match="EXP-XXX"):
        _normalize_experiment_id("EXP-18")
