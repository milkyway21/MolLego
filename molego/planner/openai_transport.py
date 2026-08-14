"""Deterministic pocket prompts and dependency-free OpenAI-compatible transport."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Mapping
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from ..core.fragment_token import ChemicalAction
from ..design.protocol import BranchDecisionType, GraphOperation, PlacementMode


class PocketPromptV1:
    """Render Stage-1 state into stable, explicitly labelled planner text."""

    VERSION = "PocketPromptV1"

    @staticmethod
    def _json(value: Any) -> str:
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )

    @classmethod
    def render(cls, payload: Mapping[str, Any]) -> str:
        current = payload.get("current_state", {})
        if not isinstance(current, Mapping):
            raise ValueError("current_state must be an object")
        known = {
            "protocol_version", "phase", "initial_state", "current_state", "history"
        }
        task = {key: payload[key] for key in sorted(payload) if key not in known}
        return "\n".join((
            f"PROMPT_VERSION: {cls.VERSION}",
            f"PROTOCOL_VERSION: {payload.get('protocol_version', '')}",
            f"PHASE: {payload.get('phase', '')}",
            f"POCKET_CONTEXT_JSON: {cls._json(current.get('pocket'))}",
            f"CURRENT_MOLECULE_JSON: {cls._json(current.get('molecule'))}",
            f"BRANCH_STATE_JSON: {cls._json(current)}",
            f"INITIAL_STATE_JSON: {cls._json(payload.get('initial_state'))}",
            f"HISTORY_JSON: {cls._json(payload.get('history', []))}",
            f"TASK_JSON: {cls._json(task)}",
            "Return only an object matching the supplied JSON schema.",
        ))


def _nullable(kind: str) -> dict[str, Any]:
    return {"type": [kind, "null"]}


def planner_response_schema(phase: str) -> dict[str, Any]:
    """Return the strict output envelope used by both HTTP surfaces."""
    if phase == "propose":
        action_properties: dict[str, Any] = {
            "proposal_id": {"type": "string"},
            "branch_id": {"type": "string"},
            "chemical_action": {
                "type": "string", "enum": [item.value for item in ChemicalAction]
            },
            "operation": {
                "type": "string", "enum": [item.value for item in GraphOperation]
            },
            "target_hotspot_id": _nullable("string"),
            "parent_atom": _nullable("integer"),
            "secondary_atom": _nullable("integer"),
            "fragment_id": _nullable("integer"),
            "fragment_smiles": _nullable("string"),
            "fragment_atom": {"type": "integer", "minimum": 0},
            "bond_type": {"type": "integer", "enum": [1, 2, 3, 4]},
            "replacement_atomic_num": _nullable("integer"),
            "target_ring_atoms": {"type": "array", "items": {"type": "integer"}},
            "placement_mode": {
                "type": "string", "enum": [item.value for item in PlacementMode]
            },
            "expected_effects": {"type": "array", "items": {"type": "string"}},
        }
        return {
            "type": "object",
            "properties": {
                "actions": {
                    "type": "array",
                    "maxItems": 100,
                    "items": {
                        "type": "object",
                        "properties": action_properties,
                        "required": list(action_properties),
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["actions"],
            "additionalProperties": False,
        }
    if phase == "decide":
        decision_properties = {
            "proposal_id": {"type": "string"},
            "decision": {
                "type": "string", "enum": [item.value for item in BranchDecisionType]
            },
            "reason": {"type": "string", "maxLength": 2000},
        }
        return {
            "type": "object",
            "properties": {
                "decisions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": decision_properties,
                        "required": list(decision_properties),
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["decisions"],
            "additionalProperties": False,
        }
    raise ValueError(f"unsupported planner phase: {phase}")


class OpenAICompatibleTransport:
    """Call Responses first and optionally fall back to Chat Completions.

    Branch history remains entirely in the caller payload. Provider conversation
    identifiers are deliberately not used, so sibling branches cannot share state.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str,
        *,
        allow_chat_fallback: bool = True,
        timeout_seconds: float = 30.0,
        max_retries: int = 1,
        max_request_bytes: int = 4_000_000,
        max_response_bytes: int = 4_000_000,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        if not base_url.startswith(("https://", "http://")):
            raise ValueError("base_url must be an HTTP(S) URL")
        if not model or not api_key_env:
            raise ValueError("model and api_key_env are required")
        if timeout_seconds <= 0 or timeout_seconds > 300:
            raise ValueError("timeout_seconds must be in (0, 300]")
        if not 0 <= max_retries <= 3:
            raise ValueError("max_retries must be in [0, 3]")
        if min(max_request_bytes, max_response_bytes) < 64:
            raise ValueError("request/response limits must be at least 64 bytes")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.allow_chat_fallback = allow_chat_fallback
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.max_request_bytes = max_request_bytes
        self.max_response_bytes = max_response_bytes
        self._opener = opener or urlopen
        self.request_log: list[dict[str, Any]] = []

    def request(self, phase: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            raise RuntimeError(
                f"API key environment variable {self.api_key_env!r} is not set"
            )
        prompt = PocketPromptV1.render(payload)
        schema = planner_response_schema(phase)
        try:
            return self._call("responses", phase, prompt, schema, api_key)
        except HTTPError as exc:
            if not (
                self.allow_chat_fallback and exc.code in {400, 404, 405, 501}
            ):
                raise RuntimeError(f"provider HTTP error: {exc.code}") from exc
        return self._call("chat/completions", phase, prompt, schema, api_key)

    def _call(self, surface, phase, prompt, schema, api_key):
        name = f"molego_{phase}_v1"
        if surface == "responses":
            body = {
                "model": self.model,
                "store": False,
                "input": [{"role": "user", "content": [
                    {"type": "input_text", "text": prompt}
                ]}],
                "text": {"format": {
                    "type": "json_schema", "name": name,
                    "strict": True, "schema": schema,
                }},
            }
        else:
            body = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": name, "strict": True, "schema": schema,
                }},
            }
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        if len(encoded) > self.max_request_bytes:
            raise RuntimeError("provider request is too large")
        url = f"{self.base_url}/{surface}"
        request = Request(
            url,
            data=encoded,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        request_metadata = {
            "phase": phase,
            "surface": surface,
            "url": url,
            "request_bytes": len(encoded),
            "request_sha256": hashlib.sha256(encoded).hexdigest(),
        }
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                with self._opener(request, timeout=self.timeout_seconds) as response:
                    raw = response.read(self.max_response_bytes + 1)
                    http_status = getattr(response, "status", 200)
                if len(raw) > self.max_response_bytes:
                    raise RuntimeError("provider response is too large")
                self.request_log.append({
                    **request_metadata,
                    "attempt": attempt + 1,
                    "http_status": http_status,
                    "response_bytes": len(raw),
                })
                return self._extract(surface, raw)
            except HTTPError as exc:
                self.request_log.append({
                    **request_metadata,
                    "attempt": attempt + 1,
                    "http_status": exc.code,
                    "response_bytes": 0,
                })
                if exc.code in {408, 409, 429, 500, 502, 503, 504} and attempt < self.max_retries:
                    continue
                raise
            except (URLError, TimeoutError, OSError) as exc:
                last_error = exc
        if last_error is not None:
            raise RuntimeError("provider request failed after bounded retries") from last_error
        raise RuntimeError("provider request failed")

    @staticmethod
    def _extract(surface: str, raw: bytes) -> Mapping[str, Any]:
        try:
            envelope = json.loads(raw)
            if surface == "responses":
                text = next(
                    item["text"]
                    for output in envelope["output"]
                    for item in output.get("content", [])
                    if item.get("type") == "output_text"
                )
            else:
                text = envelope["choices"][0]["message"]["content"]
            result = json.loads(text) if isinstance(text, str) else text
        except (KeyError, IndexError, StopIteration, TypeError, json.JSONDecodeError) as exc:
            raise RuntimeError("provider returned an invalid structured response") from exc
        if not isinstance(result, dict):
            raise RuntimeError("provider structured response must be an object")
        return result
