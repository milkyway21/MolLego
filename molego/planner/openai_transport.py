"""Deterministic pocket prompts and dependency-free OpenAI-compatible transport."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from ..core.fragment_token import ChemicalAction
from ..design.protocol import BranchDecisionType, GraphOperation, PlacementMode


_REASONING_EFFORTS = {"none", "low", "medium", "high", "xhigh", "max"}
_DEFAULT_USER_AGENT = "MoLego/0.1"


class ProviderTransportError(RuntimeError):
    """Sanitized failure at the external model-provider boundary."""


class ProviderWireBudgetExceeded(ProviderTransportError):
    """Raised before a request would exceed the configured wire-attempt cap."""


@dataclass(frozen=True)
class StructuredProviderResponse:
    """Structured model output plus opaque Responses lineage metadata."""

    response_id: str | None
    payload: Mapping[str, Any]
    model: str | None
    usage: Mapping[str, Any]
    reasoning: Mapping[str, Any] = field(default_factory=dict)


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
        allow_insecure_http: bool = False,
        reasoning_effort: str | None = None,
        max_output_tokens: int | None = None,
        max_wire_attempts: int | None = None,
        initial_wire_attempts: int = 0,
        user_agent: str = _DEFAULT_USER_AGENT,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        base_url = _validate_base_url(
            base_url, allow_insecure_http=allow_insecure_http
        )
        if not model or not api_key_env:
            raise ValueError("model and api_key_env are required")
        if timeout_seconds <= 0 or timeout_seconds > 300:
            raise ValueError("timeout_seconds must be in (0, 300]")
        if not 0 <= max_retries <= 3:
            raise ValueError("max_retries must be in [0, 3]")
        if min(max_request_bytes, max_response_bytes) < 64:
            raise ValueError("request/response limits must be at least 64 bytes")
        if reasoning_effort is not None and reasoning_effort not in _REASONING_EFFORTS:
            raise ValueError(
                "reasoning_effort must be one of none/low/medium/high/xhigh/max"
            )
        if max_output_tokens is not None and not 1 <= max_output_tokens <= 128_000:
            raise ValueError("max_output_tokens must be in [1, 128000]")
        if max_wire_attempts is not None and max_wire_attempts < 1:
            raise ValueError("max_wire_attempts must be positive")
        if initial_wire_attempts < 0:
            raise ValueError("initial_wire_attempts cannot be negative")
        if (
            max_wire_attempts is not None
            and initial_wire_attempts > max_wire_attempts
        ):
            raise ValueError("initial_wire_attempts cannot exceed max_wire_attempts")
        user_agent = _validate_user_agent(user_agent)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.allow_chat_fallback = allow_chat_fallback
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.max_request_bytes = max_request_bytes
        self.max_response_bytes = max_response_bytes
        self.reasoning_effort = reasoning_effort
        self.max_output_tokens = max_output_tokens
        self.max_wire_attempts = max_wire_attempts
        self.user_agent = user_agent
        self._wire_attempt_count = initial_wire_attempts
        self._opener = opener or urlopen
        self.request_log: list[dict[str, Any]] = []

    @property
    def wire_attempt_count(self) -> int:
        """Return all HTTP attempts, including sanitized network failures."""

        return self._wire_attempt_count

    def request(self, phase: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            raise ProviderTransportError(
                f"API key environment variable {self.api_key_env!r} is not set"
            )
        prompt = PocketPromptV1.render(payload)
        schema = planner_response_schema(phase)
        return self._request_prompt(
            phase, prompt, schema, f"molego_{phase}_v1", api_key
        )

    def request_structured(
        self,
        phase: str,
        prompt: str,
        schema: Mapping[str, Any],
        schema_name: str,
    ) -> Mapping[str, Any]:
        """Send a caller-rendered strict prompt without provider-side state."""

        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            raise ProviderTransportError(
                f"API key environment variable {self.api_key_env!r} is not set"
            )
        if not prompt or not schema_name:
            raise ValueError("prompt and schema_name are required")
        return self._request_prompt(phase, prompt, schema, schema_name, api_key)

    def request_structured_with_state(
        self,
        phase: str,
        prompt: str,
        schema: Mapping[str, Any],
        schema_name: str,
        *,
        previous_response_id: str | None = None,
        store: bool = False,
    ) -> StructuredProviderResponse:
        """Send a Responses-only request and expose its opaque lineage ID.

        This opt-in method is intended for bounded provider conformance tests and
        future branch-local sessions. The ordinary AllAI path remains stateless.
        """

        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            raise ProviderTransportError(
                f"API key environment variable {self.api_key_env!r} is not set"
            )
        if not prompt or not schema_name:
            raise ValueError("prompt and schema_name are required")
        _validate_response_id(previous_response_id)
        result = self._call(
            "responses",
            phase,
            prompt,
            schema,
            api_key,
            schema_name,
            previous_response_id=previous_response_id,
            store=store,
            include_state=True,
        )
        assert isinstance(result, StructuredProviderResponse)
        if result.response_id is None:
            raise ProviderTransportError("provider response is missing a response id")
        return result

    def _request_prompt(
        self,
        phase: str,
        prompt: str,
        schema: Mapping[str, Any],
        schema_name: str,
        api_key: str,
    ) -> Mapping[str, Any]:
        try:
            return self._call(
                "responses", phase, prompt, schema, api_key, schema_name
            )
        except HTTPError as exc:
            if not (
                self.allow_chat_fallback and exc.code in {400, 404, 405, 501}
            ):
                raise ProviderTransportError(
                    f"provider HTTP error: {exc.code}"
                ) from exc
        return self._call(
            "chat/completions", phase, prompt, schema, api_key, schema_name
        )

    def _call(
        self,
        surface,
        phase,
        prompt,
        schema,
        api_key,
        schema_name=None,
        *,
        previous_response_id=None,
        store=None,
        include_state=False,
    ):
        name = schema_name or f"molego_{phase}_v1"
        if surface == "responses":
            body = {
                "model": self.model,
                "store": False if store is None else store,
                "input": [{"role": "user", "content": [
                    {"type": "input_text", "text": prompt}
                ]}],
                "text": {"format": {
                    "type": "json_schema", "name": name,
                    "strict": True, "schema": schema,
                }},
            }
            if previous_response_id is not None:
                body["previous_response_id"] = previous_response_id
            if self.reasoning_effort is not None:
                body["reasoning"] = {"effort": self.reasoning_effort}
            if self.max_output_tokens is not None:
                body["max_output_tokens"] = self.max_output_tokens
        else:
            body = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": name, "strict": True, "schema": schema,
                }},
            }
            if self.reasoning_effort is not None:
                body["reasoning_effort"] = self.reasoning_effort
            if self.max_output_tokens is not None:
                body["max_completion_tokens"] = self.max_output_tokens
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
                "User-Agent": self.user_agent,
            },
            method="POST",
        )
        request_metadata = {
            "phase": phase,
            "surface": surface,
            "provider_host": urlsplit(self.base_url).hostname,
            "request_bytes": len(encoded),
            "request_sha256": hashlib.sha256(encoded).hexdigest(),
        }
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            if (
                self.max_wire_attempts is not None
                and self._wire_attempt_count >= self.max_wire_attempts
            ):
                raise ProviderWireBudgetExceeded(
                    "provider wire-attempt budget exhausted"
                )
            self._wire_attempt_count += 1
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
                    "outcome": "SUCCESS",
                })
                result = self._extract_provider_response(surface, raw)
                return result if include_state else result.payload
            except HTTPError as exc:
                self.request_log.append({
                    **request_metadata,
                    "attempt": attempt + 1,
                    "http_status": exc.code,
                    "response_bytes": 0,
                    "outcome": "HTTP_ERROR",
                })
                if exc.code in {408, 409, 429, 500, 502, 503, 504} and attempt < self.max_retries:
                    continue
                raise
            except (URLError, TimeoutError, OSError) as exc:
                last_error = exc
                self.request_log.append({
                    **request_metadata,
                    "attempt": attempt + 1,
                    "http_status": None,
                    "response_bytes": 0,
                    "outcome": "NETWORK_ERROR",
                })
        if last_error is not None:
            raise ProviderTransportError(
                "provider request failed after bounded retries"
            ) from last_error
        raise ProviderTransportError("provider request failed")

    @staticmethod
    def _extract_provider_response(
        surface: str, raw: bytes
    ) -> StructuredProviderResponse:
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
        response_id = envelope.get("id")
        model = envelope.get("model")
        usage = envelope.get("usage", {})
        reasoning = envelope.get("reasoning", {})
        if reasoning is None:
            reasoning = {}
        if response_id is not None and not isinstance(response_id, str):
            raise RuntimeError("provider returned an invalid response id")
        if model is not None and not isinstance(model, str):
            raise RuntimeError("provider returned an invalid model identifier")
        if not isinstance(usage, Mapping):
            raise RuntimeError("provider returned invalid usage metadata")
        if not isinstance(reasoning, Mapping):
            raise RuntimeError("provider returned invalid reasoning metadata")
        return StructuredProviderResponse(
            response_id=response_id,
            payload=result,
            model=model,
            usage=dict(usage),
            reasoning=dict(reasoning),
        )

    @staticmethod
    def _extract(surface: str, raw: bytes) -> Mapping[str, Any]:
        """Backward-compatible structured-payload extractor."""

        return OpenAICompatibleTransport._extract_provider_response(
            surface, raw
        ).payload


def _validate_user_agent(user_agent: str) -> str:
    """Reject ambiguous or header-injection-capable User-Agent values."""

    if (
        not isinstance(user_agent, str)
        or not 1 <= len(user_agent) <= 256
        or user_agent != user_agent.strip()
        or any(not 0x20 <= ord(character) <= 0x7E for character in user_agent)
    ):
        raise ValueError(
            "user_agent must be 1-256 visible ASCII characters without edge spaces"
        )
    return user_agent


def _validate_base_url(base_url: str, *, allow_insecure_http: bool) -> str:
    """Validate a provider URL before an API credential can be sent to it."""

    try:
        parsed = urlsplit(base_url)
        _ = parsed.port
    except ValueError as exc:
        raise ValueError("base_url is not a valid HTTP(S) URL") from exc
    if parsed.scheme not in {"https", "http"} or not parsed.hostname:
        raise ValueError("base_url must be an HTTP(S) URL with a host")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("base_url must not contain embedded credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("base_url must not contain a query or fragment")
    if parsed.scheme == "http" and not (
        allow_insecure_http or _is_loopback_host(parsed.hostname)
    ):
        raise ValueError(
            "plain HTTP is allowed only for loopback hosts unless "
            "allow_insecure_http=True"
        )
    return base_url.rstrip("/")


def _is_loopback_host(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _validate_response_id(response_id: str | None) -> None:
    if response_id is None:
        return
    if not isinstance(response_id, str) or not 1 <= len(response_id) <= 512:
        raise ValueError("previous_response_id must be a non-empty bounded string")
    if any(ord(character) < 32 for character in response_id):
        raise ValueError("previous_response_id must not contain control characters")
