"""Registered MoLego-AllAI provider conversation conformance runner.

The probe uses synthetic text markers only. It does not send protein, ligand,
prompt transcripts, credentials, or scientific data to the provider.
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from typing import Any
import uuid
from urllib.parse import urlsplit

from omegaconf import OmegaConf
import torch

from molego.planner.openai_transport import OpenAICompatibleTransport
from molego.planner.provider_conformance import (
    ConversationProbeTokens,
    run_provider_conversation_conformance,
)
from molego.planner.responses_websocket import ResponsesWebSocketTransport
from molego.utils.paths import require_registered_experiment, resolve_run_dir


ROOT = Path(__file__).resolve().parents[1]
_EXP_ID_PATTERN = re.compile(r"^EXP-[0-9]{3}$")


def _atomic_json(path: Path, payload: MappingJSON) -> None:
    if path.exists():
        raise FileExistsError(path)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


MappingJSON = dict[str, Any]


def _normalize_experiment_id(value: str) -> str:
    """Normalize and validate a registry experiment identifier."""

    exp_id = value.strip().upper()
    if _EXP_ID_PATTERN.fullmatch(exp_id) is None:
        raise ValueError("experiment id must use the EXP-XXX form")
    return exp_id


def _package_version(distribution: str) -> str | None:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None


def _environment_snapshot(capture: str) -> MappingJSON:
    return {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "capture": capture,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "conda_environment": Path(os.environ.get("CONDA_PREFIX", "")).name or None,
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "websockets": _package_version("websockets"),
    }


def _git_snapshot() -> MappingJSON:
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    status = subprocess.check_output(
        ["git", "status", "--porcelain=v1"], cwd=ROOT, text=True
    )
    diff = subprocess.check_output(
        ["git", "diff", "--binary", "HEAD"], cwd=ROOT
    )
    return {
        "commit": commit,
        "uncommitted_changes": bool(status.strip()),
        "status_sha256": hashlib.sha256(status.encode()).hexdigest(),
        "tracked_diff_sha256": hashlib.sha256(diff).hexdigest(),
    }


def _safe_exception(exc: BaseException) -> MappingJSON:
    code = getattr(exc, "code", None)
    cause_code = getattr(getattr(exc, "__cause__", None), "code", None)
    return {
        "type": type(exc).__name__,
        "code": str(code or cause_code or "provider_smoke_failed")[:80],
    }


def _load_config(exp_id: str) -> tuple[Any, MappingJSON, Path]:
    suffix = exp_id[4:]
    path = (
        ROOT
        / "configs"
        / "experiments"
        / f"exp_{suffix}_allai_provider_conversation_smoke.yaml"
    )
    config_object = OmegaConf.load(path)
    config = OmegaConf.to_container(config_object, resolve=True)
    if not isinstance(config, dict) or config.get("experiment_id") != exp_id:
        raise RuntimeError(f"invalid {exp_id} configuration")
    return config_object, config, path


def _configure_credential(
    config: MappingJSON,
    auth_json: str | None,
) -> str:
    """Expose a local auth field to this process without persisting its value."""

    provider = config.get("provider")
    if not isinstance(provider, dict):
        raise RuntimeError("provider configuration must be an object")
    api_key_env = str(provider["api_key_env"])
    if os.environ.get(api_key_env):
        return "environment_variable"
    if auth_json is None:
        raise RuntimeError("configured MoLego provider API key is unavailable")
    path = Path(auth_json).expanduser().resolve(strict=True)
    if path.stat().st_size > 1024 * 1024:
        raise RuntimeError("credential JSON is unexpectedly large")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError("credential JSON must contain an object")
    field_name = str(provider.get("auth_json_field", "OPENAI_API_KEY"))
    value = payload.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError("configured credential JSON field is unavailable")
    os.environ[api_key_env] = value.strip()
    return "local_auth_json"


def _run(config: MappingJSON) -> MappingJSON:
    provider = config["provider"]
    if not isinstance(provider, dict):
        raise RuntimeError("provider configuration must be an object")
    api_key_env = str(provider["api_key_env"])
    if not os.environ.get(api_key_env):
        raise RuntimeError("configured MoLego provider API key is unavailable")
    common = {
        "base_url": str(provider["base_url"]),
        "model": str(provider["model"]),
        "api_key_env": api_key_env,
        "reasoning_effort": str(provider["reasoning_effort"]),
        "max_output_tokens": int(provider["max_output_tokens"]),
        "timeout_seconds": float(provider["timeout_seconds"]),
        "max_request_bytes": int(provider["max_request_bytes"]),
        "max_response_bytes": int(provider["max_response_bytes"]),
        "user_agent": str(provider.get("user_agent", "MoLego/0.1")),
    }
    http_transport = OpenAICompatibleTransport(
        **common,
        allow_chat_fallback=False,
        max_retries=0,
    )
    websocket_transport = ResponsesWebSocketTransport(
        **common,
        store=False,
        websocket_beta_header=str(provider.get(
            "websocket_beta_header", "responses_websockets=2026-02-06"
        )),
        max_events_per_drain=int(provider["max_events_per_drain"]),
    )
    tokens = ConversationProbeTokens.from_seed(
        f"{config['experiment_id']}:{config['seed']}:provider-conversation-v1"
    )
    report = run_provider_conversation_conformance(
        http_transport=http_transport,
        websocket_transport=websocket_transport,
        tokens=tokens,
    )
    requested_model = str(provider["model"])
    requested_effort = str(provider["reasoning_effort"])
    models_observed = report.get("models_observed", [])
    efforts_observed = report.get("reasoning_effort_observed", {})
    report["checks"]["provider_model_matches_requested"] = (
        bool(models_observed)
        and all(
            item == requested_model or item.startswith(f"{requested_model}-")
            for item in models_observed
        )
    )
    report["checks"]["provider_reasoning_effort_matches_requested"] = (
        len(efforts_observed) == 7
        and all(item == requested_effort for item in efforts_observed.values())
    )
    report["success"] = all(report["checks"].values())
    return {
        **report,
        "experiment_id": config["experiment_id"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "requested_model": requested_model,
        "requested_reasoning_effort": requested_effort,
        "provider_host": urlsplit(str(provider["base_url"])).hostname,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-id", required=True)
    parser.add_argument(
        "--auth-json",
        default=None,
        help="Local untracked credential JSON; its path/value are not persisted",
    )
    args = parser.parse_args()
    exp_id = _normalize_experiment_id(args.exp_id)
    require_registered_experiment(exp_id)
    config_object, config, config_path = _load_config(exp_id)
    credential_source = _configure_credential(config, args.auth_json)

    output_dir = resolve_run_dir(exp_id, create=True)
    evidence_path = output_dir / "smoke_allai_provider_conversation.json"
    snapshot_path = output_dir / "config.snapshot.yaml"
    if evidence_path.exists() or snapshot_path.exists():
        raise FileExistsError(f"{exp_id} evidence already exists")
    OmegaConf.save(config_object, snapshot_path)
    before = _environment_snapshot("before_provider_smoke")
    _atomic_json(output_dir / "environment_before.json", before)

    status = "failed"
    report: MappingJSON
    try:
        report = _run(config)
        status = "completed" if report["success"] else "failed"
    except Exception as exc:
        report = {
            "schema_version": "1.0",
            "experiment_id": exp_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "success": False,
            "checks": {},
            "exception": _safe_exception(exc),
            "scientific_result": False,
            "limitations": [
                "provider conformance did not complete",
                "no molecule generation, docking, affinity or activity evaluation",
            ],
        }
    _atomic_json(evidence_path, report)
    _atomic_json(output_dir / "metrics.json", {
        "success": report["success"],
        "checks": report.get("checks", {}),
        "usage": report.get("usage", {}),
    })

    after = _environment_snapshot("after_provider_smoke")
    _atomic_json(output_dir / "environment_after.json", after)
    comparable_before = {k: v for k, v in before.items() if k not in {"capture", "captured_at"}}
    comparable_after = {k: v for k, v in after.items() if k not in {"capture", "captured_at"}}
    metadata = {
        "experiment_id": exp_id,
        "command": (
            "python scripts/run_allai_provider_conversation_smoke.py "
            f"--exp-id {exp_id} --auth-json <redacted-local-path>"
        ),
        "config": str(config_path.relative_to(ROOT)),
        "status": status,
        "git": _git_snapshot(),
        "environment_unchanged_during_smoke": comparable_before == comparable_after,
        "credential_source": credential_source,
        "credential_persisted_in_results": False,
    }
    _atomic_json(output_dir / "run_metadata.json", metadata)
    print(json.dumps({
        "experiment_id": exp_id,
        "status": status,
        "success": report["success"],
        "checks": report.get("checks", {}),
    }, sort_keys=True))
    if status != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
