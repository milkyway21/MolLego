from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from molego.planner.codex_cli_transport import CodexCLITransport


def _config(path: Path, *, websockets: bool = False) -> None:
    path.mkdir(parents=True)
    (path / "config.toml").write_text(
        "\n".join((
            'model = "gpt-5.6-luna"',
            'model_provider = "molego_http"',
            '[model_providers.molego_http]',
            'base_url = "https://ai.fuck-clau.de"',
            'wire_api = "responses"',
            'env_key = "OPENAI_API_KEY"',
            'requires_openai_auth = true',
            f"supports_websockets = {'true' if websockets else 'false'}",
        )) + "\n",
        encoding="utf-8",
    )


def test_codex_cli_transport_starts_then_resumes_one_http_thread(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-secret")
    executable = tmp_path / "codex"
    executable.write_text("fixture", encoding="utf-8")
    codex_home = tmp_path / "codex_home"
    _config(codex_home)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    calls = []

    def runner(args, **kwargs):
        calls.append((list(args), kwargs))
        output = Path(args[args.index("--output-last-message") + 1])
        output.write_text(json.dumps({"ok": True}), encoding="utf-8")
        stdout = "\n".join((
            json.dumps({
                "type": "thread.started",
                "thread_id": "01a02497-5caf-7c83-87ae-da4028277746",
            }),
            json.dumps({"type": "turn.completed"}),
        ))
        return subprocess.CompletedProcess(args, 0, stdout=stdout, stderr="")

    transport = CodexCLITransport(
        codex_executable=executable,
        codex_home=codex_home,
        workdir=workspace,
        expected_base_url="https://ai.fuck-clau.de",
        expected_model="gpt-5.6-luna",
        command_runner=runner,
    )
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }

    transport.begin_conversation()
    assert transport.request_structured("propose", "POCKET_ONCE", schema, "p") == {
        "ok": True
    }
    assert transport.request_structured("decide", "RESULTS_ONLY", schema, "d") == {
        "ok": True
    }

    assert "resume" not in calls[0][0]
    assert calls[1][0][1:3] == ["exec", "resume"]
    assert "01a02497-5caf-7c83-87ae-da4028277746" in calls[1][0]
    assert calls[0][1]["env"]["CODEX_HOME"] == str(codex_home)
    assert transport.wire_attempt_count == 2
    assert all("thread_id" not in item for item in transport.request_log)
    assert all("thread_sha256" in item for item in transport.request_log)


def test_codex_cli_transport_rejects_websocket_provider_config(tmp_path):
    executable = tmp_path / "codex"
    executable.write_text("fixture", encoding="utf-8")
    codex_home = tmp_path / "codex_home"
    _config(codex_home, websockets=True)
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    with pytest.raises(ValueError, match="supports_websockets=false"):
        CodexCLITransport(
            codex_executable=executable,
            codex_home=codex_home,
            workdir=workspace,
            expected_base_url="https://ai.fuck-clau.de",
            expected_model="gpt-5.6-luna",
        )


def test_codex_cli_transport_can_resume_a_persisted_thread_on_first_turn(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-secret")
    executable = tmp_path / "codex"
    executable.write_text("fixture", encoding="utf-8")
    codex_home = tmp_path / "codex_home"
    _config(codex_home)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    calls = []

    def runner(args, **kwargs):
        calls.append((list(args), kwargs))
        output = Path(args[args.index("--output-last-message") + 1])
        output.write_text(json.dumps({"ok": True}), encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    thread_id = "01a02497-5caf-7c83-87ae-da4028277746"
    transport = CodexCLITransport(
        codex_executable=executable,
        codex_home=codex_home,
        workdir=workspace,
        expected_base_url="https://ai.fuck-clau.de",
        expected_model="gpt-5.6-luna",
        resume_thread_id=thread_id,
        command_runner=runner,
    )
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }

    transport.begin_conversation()
    assert transport.request_structured("propose", "CONTINUE", schema, "p") == {
        "ok": True
    }
    assert calls[0][0][1:3] == ["exec", "resume"]
    assert thread_id in calls[0][0]
