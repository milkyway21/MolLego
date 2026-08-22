"""Persistent WSL Codex CLI transport for MoLego-AllAI conversations."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import tomllib
from typing import Any

from .openai_transport import ProviderTransportError


class CodexCLITransport:
    """Run strict AllAI turns through one resumable HTTP Codex CLI thread."""

    def __init__(
        self,
        *,
        codex_executable: str | Path,
        codex_home: str | Path,
        workdir: str | Path,
        expected_base_url: str,
        expected_model: str,
        timeout_seconds: float = 28_800.0,
        max_wire_attempts: int | None = None,
        initial_wire_attempts: int = 0,
        resume_thread_id: str | None = None,
        command_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> None:
        self.codex_executable = Path(codex_executable).expanduser().resolve()
        self.codex_home = Path(codex_home).expanduser().resolve()
        self.workdir = Path(workdir).expanduser().resolve()
        if not self.codex_executable.is_file():
            raise FileNotFoundError(
                f"Codex CLI executable does not exist: {self.codex_executable}"
            )
        if not self.workdir.is_dir():
            raise NotADirectoryError(f"Codex CLI workdir is invalid: {self.workdir}")
        config_path = self.codex_home / "config.toml"
        if not config_path.is_file():
            raise FileNotFoundError(f"Codex CLI config does not exist: {config_path}")
        if not 1 <= timeout_seconds <= 86_400:
            raise ValueError("Codex CLI timeout_seconds must be in [1, 86400]")
        if max_wire_attempts is not None and max_wire_attempts < 1:
            raise ValueError("max_wire_attempts must be positive")
        if initial_wire_attempts < 0:
            raise ValueError("initial_wire_attempts cannot be negative")
        if resume_thread_id is not None and (
            not isinstance(resume_thread_id, str) or not resume_thread_id.strip()
        ):
            raise ValueError("resume_thread_id must be a non-empty string")
        if (
            max_wire_attempts is not None
            and initial_wire_attempts > max_wire_attempts
        ):
            raise ValueError("initial_wire_attempts cannot exceed max_wire_attempts")

        with config_path.open("rb") as handle:
            config = tomllib.load(handle)
        provider_id = config.get("model_provider")
        providers = config.get("model_providers", {})
        provider = (
            providers.get(provider_id, {})
            if isinstance(providers, Mapping) and isinstance(provider_id, str)
            else {}
        )
        if not isinstance(provider, Mapping):
            provider = {}
        if str(config.get("model", "")) != expected_model:
            raise ValueError("Codex CLI config model does not match requested model")
        configured_base = str(provider.get("base_url", "")).rstrip("/")
        if configured_base != expected_base_url.rstrip("/"):
            raise ValueError("Codex CLI provider base_url does not match requested endpoint")
        if provider.get("wire_api") != "responses":
            raise ValueError("Codex CLI provider wire_api must be responses")
        if provider.get("supports_websockets") is not False:
            raise ValueError(
                "Codex CLI HTTP mode requires supports_websockets=false"
            )
        api_key_env = provider.get("env_key")
        if not isinstance(api_key_env, str) or not api_key_env:
            raise ValueError("Codex CLI provider requires a bounded env_key")

        self.api_key_env = api_key_env
        self.timeout_seconds = float(timeout_seconds)
        self.max_wire_attempts = max_wire_attempts
        self._wire_attempt_count = initial_wire_attempts
        self._command_runner = command_runner
        self._resume_thread_id = resume_thread_id.strip() if resume_thread_id else None
        self._thread_id: str | None = None
        self.request_log: list[dict[str, Any]] = []

    @property
    def wire_attempt_count(self) -> int:
        """Return the number of Codex CLI turns started by this transport."""

        return self._wire_attempt_count

    def begin_conversation(self) -> None:
        """Start a fresh branch-local Codex thread on the next request."""

        # A persisted AllAI episode can opt into continuing its existing Codex
        # thread.  The normal path remains a fresh branch-local conversation.
        self._thread_id = self._resume_thread_id
        self._resume_thread_id = None

    def request_structured(
        self,
        phase: str,
        prompt: str,
        schema: Mapping[str, Any],
        schema_name: str,
    ) -> Mapping[str, Any]:
        """Run or resume Codex and return its schema-constrained final message."""

        if not prompt or not schema_name:
            raise ValueError("prompt and schema_name are required")
        if (
            self.max_wire_attempts is not None
            and self._wire_attempt_count >= self.max_wire_attempts
        ):
            raise ProviderTransportError("Codex CLI wire-attempt budget exhausted")
        environment = os.environ.copy()
        if not environment.get(self.api_key_env):
            raise ProviderTransportError(
                f"API key environment variable {self.api_key_env!r} is not set"
            )
        environment["CODEX_HOME"] = str(self.codex_home)
        state_dir = self.codex_home / "transport_tmp"
        state_dir.mkdir(parents=True, exist_ok=True)
        mode = "start" if self._thread_id is None else "resume"
        started = time.monotonic()
        self._wire_attempt_count += 1
        with tempfile.TemporaryDirectory(
            prefix="turn-", dir=state_dir
        ) as temporary:
            turn_dir = Path(temporary)
            schema_path = turn_dir / "schema.json"
            output_path = turn_dir / "last_message.json"
            schema_path.write_text(
                json.dumps(schema, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
            if self._thread_id is None:
                command = [
                    str(self.codex_executable),
                    "exec",
                    "--strict-config",
                    "--sandbox",
                    "read-only",
                    "--skip-git-repo-check",
                    "--json",
                    "--output-schema",
                    str(schema_path),
                    "--output-last-message",
                    str(output_path),
                    "-C",
                    str(self.workdir),
                    "-",
                ]
            else:
                command = [
                    str(self.codex_executable),
                    "exec",
                    "resume",
                    "--strict-config",
                    "--skip-git-repo-check",
                    "--json",
                    "--output-schema",
                    str(schema_path),
                    "--output-last-message",
                    str(output_path),
                    self._thread_id,
                    "-",
                ]
            completed = self._command_runner(
                command,
                cwd=self.workdir,
                env=environment,
                input=prompt,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
            )
            if completed.returncode != 0:
                raise ProviderTransportError(
                    f"Codex CLI {mode} turn failed with exit code "
                    f"{completed.returncode}"
                )
            if len(completed.stdout.encode("utf-8")) > 64 * 1024 * 1024:
                raise ProviderTransportError("Codex CLI event stream is too large")
            observed_thread = self._thread_from_events(completed.stdout)
            if self._thread_id is None:
                if observed_thread is None:
                    raise ProviderTransportError(
                        "Codex CLI start turn returned no thread id"
                    )
                self._thread_id = observed_thread
            elif observed_thread is not None and observed_thread != self._thread_id:
                raise ProviderTransportError(
                    "Codex CLI resume returned a different thread id"
                )
            if not output_path.is_file() or output_path.stat().st_size > 4_000_000:
                raise ProviderTransportError(
                    "Codex CLI returned no bounded final structured message"
                )
            try:
                payload = json.loads(output_path.read_text(encoding="utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ProviderTransportError(
                    "Codex CLI final message is not valid JSON"
                ) from exc
            if not isinstance(payload, Mapping):
                raise ProviderTransportError(
                    "Codex CLI final structured message must be an object"
                )
            thread_hash = hashlib.sha256(
                self._thread_id.encode("utf-8")
            ).hexdigest()
            self.request_log.append({
                "phase": phase,
                "schema_name": schema_name,
                "mode": mode,
                "transport": "codex_cli_http_responses",
                "prompt_chars": len(prompt),
                "duration_seconds": round(time.monotonic() - started, 3),
                "exit_code": completed.returncode,
                "thread_sha256": thread_hash,
            })
            return dict(payload)

    @staticmethod
    def _thread_from_events(raw: str) -> str | None:
        thread_id = None
        for line in raw.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, Mapping):
                continue
            if event.get("type") == "thread.started":
                value = event.get("thread_id")
                if isinstance(value, str) and value:
                    thread_id = value
        return thread_id
