"""Bounded Responses WebSocket transport with explicit branch lineage."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable, Iterator, Mapping, Set
from contextlib import contextmanager
from typing import Any, Protocol
from urllib.parse import urlsplit, urlunsplit

from .openai_transport import (
    OpenAICompatibleTransport,
    ProviderTransportError,
    ProviderWireBudgetExceeded,
    StructuredProviderResponse,
    _REASONING_EFFORTS,
    _DEFAULT_USER_AGENT,
    _validate_base_url,
    _validate_response_id,
    _validate_user_agent,
)


_STREAM_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,256}$")
_DEFAULT_WEBSOCKET_BETA_HEADER = "responses_websockets=2026-02-06"


class _WebSocket(Protocol):
    def send(self, message: str) -> None: ...

    def recv(self, timeout: float | None = None) -> str | bytes: ...


class ResponsesWebSocketError(ProviderTransportError):
    """Sanitized provider error without raw prompt or provider message text."""

    def __init__(
        self,
        code: str,
        *,
        stream_id: str | None = None,
        status: int | None = None,
    ) -> None:
        safe_code = _safe_error_code(code)
        super().__init__(f"provider WebSocket request failed: {safe_code}")
        self.code = safe_code
        self.stream_id = stream_id
        self.status = status


class ResponsesWebSocketTransport:
    """Reuse one Responses socket across sequential branch-local conversations."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str,
        *,
        reasoning_effort: str | None = None,
        store: bool = False,
        max_output_tokens: int | None = None,
        timeout_seconds: float = 60.0,
        max_request_bytes: int = 4_000_000,
        max_response_bytes: int = 4_000_000,
        max_events_per_drain: int = 10_000,
        max_retries: int = 1,
        max_wire_attempts: int | None = None,
        initial_wire_attempts: int = 0,
        allow_insecure_http: bool = False,
        user_agent: str = _DEFAULT_USER_AGENT,
        websocket_beta_header: str = _DEFAULT_WEBSOCKET_BETA_HEADER,
        connector: Callable[..., Any] | None = None,
    ) -> None:
        validated = _validate_base_url(
            base_url, allow_insecure_http=allow_insecure_http
        )
        if not model or not api_key_env:
            raise ValueError("model and api_key_env are required")
        if reasoning_effort is not None and reasoning_effort not in _REASONING_EFFORTS:
            raise ValueError(
                "reasoning_effort must be one of none/low/medium/high/xhigh/max"
            )
        if not isinstance(store, bool):
            raise ValueError("store must be a boolean")
        if max_output_tokens is not None and not 1 <= max_output_tokens <= 128_000:
            raise ValueError("max_output_tokens must be in [1, 128000]")
        if not 0 < timeout_seconds <= 3600:
            raise ValueError("timeout_seconds must be in (0, 3600]")
        if min(max_request_bytes, max_response_bytes) < 64:
            raise ValueError("request/response limits must be at least 64 bytes")
        if not 1 <= max_events_per_drain <= 100_000:
            raise ValueError("max_events_per_drain must be in [1, 100000]")
        if not 0 <= max_retries <= 3:
            raise ValueError("max_retries must be in [0, 3]")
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
        websocket_beta_header = _validate_websocket_beta_header(
            websocket_beta_header
        )
        self.base_url = validated
        self.websocket_url = _responses_websocket_url(validated)
        self.model = model
        self.api_key_env = api_key_env
        self.reasoning_effort = reasoning_effort
        self.store = store
        self.max_output_tokens = max_output_tokens
        self.timeout_seconds = timeout_seconds
        self.max_request_bytes = max_request_bytes
        self.max_response_bytes = max_response_bytes
        self.max_events_per_drain = max_events_per_drain
        self.max_retries = max_retries
        self.max_wire_attempts = max_wire_attempts
        self.user_agent = user_agent
        self.websocket_beta_header = websocket_beta_header
        self._connector = connector
        self._wire_attempt_count = initial_wire_attempts
        self.request_log: list[dict[str, Any]] = []

    @property
    def wire_attempt_count(self) -> int:
        """Return all WebSocket response.create attempts."""

        return self._wire_attempt_count

    def request_structured(
        self,
        phase: str,
        prompt: str,
        schema: Mapping[str, Any],
        schema_name: str,
    ) -> Mapping[str, Any]:
        """Run one bounded structured request for the AllAI transport boundary."""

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
            stream_id = f"{phase}.{self._wire_attempt_count}"
            try:
                with self.open() as session:
                    session.send_structured(
                        phase=phase,
                        stream_id=stream_id,
                        prompt=prompt,
                        schema=schema,
                        schema_name=schema_name,
                    )
                    response = session.receive_structured({stream_id})[stream_id]
                return response.payload
            except ResponsesWebSocketError:
                raise
            except Exception as exc:
                last_error = exc
                self.request_log.append({
                    "phase": phase,
                    "surface": "responses_websocket",
                    "provider_host": urlsplit(self.base_url).hostname,
                    "attempt": attempt + 1,
                    "status": "connection_error",
                    **_connection_error_metadata(exc),
                })
                if attempt < self.max_retries:
                    continue
        assert last_error is not None
        raise ResponsesWebSocketError("connection_error") from last_error

    @contextmanager
    def open(self) -> Iterator[ResponsesWebSocketSession]:
        """Open one authenticated socket without persisting the credential."""

        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            raise RuntimeError(
                f"API key environment variable {self.api_key_env!r} is not set"
            )
        connector = self._connector or _load_websocket_connector()
        with connector(
            self.websocket_url,
            additional_headers={
                "Authorization": f"Bearer {api_key}",
                "OpenAI-Beta": self.websocket_beta_header,
            },
            user_agent_header=self.user_agent,
            open_timeout=self.timeout_seconds,
            close_timeout=min(self.timeout_seconds, 10.0),
            max_size=self.max_response_bytes,
        ) as websocket:
            yield ResponsesWebSocketSession(
                websocket=websocket,
                model=self.model,
                reasoning_effort=self.reasoning_effort,
                store=self.store,
                max_output_tokens=self.max_output_tokens,
                timeout_seconds=self.timeout_seconds,
                max_request_bytes=self.max_request_bytes,
                max_response_bytes=self.max_response_bytes,
                max_events_per_drain=self.max_events_per_drain,
                provider_host=urlsplit(self.base_url).hostname,
                request_log=self.request_log,
            )


class ResponsesWebSocketSession:
    """One live Responses socket with explicit stream and lineage controls."""

    def __init__(
        self,
        *,
        websocket: _WebSocket,
        model: str,
        reasoning_effort: str | None,
        store: bool,
        max_output_tokens: int | None,
        timeout_seconds: float,
        max_request_bytes: int,
        max_response_bytes: int,
        max_events_per_drain: int,
        provider_host: str | None,
        request_log: list[dict[str, Any]],
    ) -> None:
        self.websocket = websocket
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.store = store
        self.max_output_tokens = max_output_tokens
        self.timeout_seconds = timeout_seconds
        self.max_request_bytes = max_request_bytes
        self.max_response_bytes = max_response_bytes
        self.max_events_per_drain = max_events_per_drain
        self.provider_host = provider_host
        self.request_log = request_log
        self._pending: dict[str, str] = {}

    def send_structured(
        self,
        *,
        phase: str,
        stream_id: str,
        prompt: str,
        schema: Mapping[str, Any],
        schema_name: str,
        previous_response_id: str | None = None,
    ) -> None:
        """Start one response while retaining a local audit-lane label."""

        _validate_stream_id(stream_id)
        _validate_response_id(previous_response_id)
        if self._pending:
            raise RuntimeError("a WebSocket response is already in flight")
        if not phase or not prompt or not schema_name:
            raise ValueError("phase, prompt and schema_name are required")
        body: dict[str, Any] = {
            "type": "response.create",
            "model": self.model,
            "store": self.store,
            "input": [{
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": prompt}],
            }],
            "text": {"format": {
                "type": "json_schema",
                "name": schema_name,
                "strict": True,
                "schema": schema,
            }},
        }
        if previous_response_id is not None:
            body["previous_response_id"] = previous_response_id
        if self.reasoning_effort is not None:
            body["reasoning"] = {"effort": self.reasoning_effort}
        if self.max_output_tokens is not None:
            body["max_output_tokens"] = self.max_output_tokens
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        if len(encoded) > self.max_request_bytes:
            raise RuntimeError("provider request is too large")
        self.websocket.send(encoded.decode("utf-8"))
        self._pending[stream_id] = phase
        self.request_log.append({
            "phase": phase,
            "surface": "responses_websocket",
            "provider_host": self.provider_host,
            "stream_id_sha256": hashlib.sha256(stream_id.encode()).hexdigest(),
            "request_bytes": len(encoded),
            "request_sha256": hashlib.sha256(encoded).hexdigest(),
            "status": "sent",
        })

    def receive_structured(
        self, stream_ids: Set[str]
    ) -> dict[str, StructuredProviderResponse]:
        """Drain the single in-flight response into its local audit lane."""

        expected = set(stream_ids)
        if len(expected) != 1:
            raise ValueError("exactly one local stream_id is required")
        stream_id = next(iter(expected))
        _validate_stream_id(stream_id)
        if stream_id not in self._pending:
            raise RuntimeError(f"stream {stream_id!r} has no response in flight")
        for _ in range(self.max_events_per_drain):
            raw = self.websocket.recv(timeout=self.timeout_seconds)
            encoded = raw.encode("utf-8") if isinstance(raw, str) else raw
            if not isinstance(encoded, bytes):
                raise ResponsesWebSocketError("invalid_event_type")
            if len(encoded) > self.max_response_bytes:
                raise ResponsesWebSocketError("event_too_large")
            event = _decode_event(encoded)
            event_type = event.get("type")
            if event_type == "error":
                self._pending.pop(stream_id, None)
                raise _event_error(event)
            if event_type == "response.completed":
                response = event.get("response")
                if not isinstance(response, Mapping):
                    raise ResponsesWebSocketError(
                        "invalid_completed_event", stream_id=stream_id
                    )
                parsed = OpenAICompatibleTransport._extract_provider_response(
                    "responses",
                    json.dumps(response, ensure_ascii=False).encode("utf-8"),
                )
                if parsed.response_id is None:
                    raise ResponsesWebSocketError(
                        "missing_response_id", stream_id=stream_id
                    )
                phase = self._pending.pop(stream_id)
                self.request_log.append({
                    "phase": phase,
                    "surface": "responses_websocket",
                    "provider_host": self.provider_host,
                    "stream_id_sha256": hashlib.sha256(
                        stream_id.encode()
                    ).hexdigest(),
                    "response_id_sha256": hashlib.sha256(
                        parsed.response_id.encode()
                    ).hexdigest(),
                    "status": "completed",
                })
                return {stream_id: parsed}
            elif event_type in {"response.failed", "response.incomplete"}:
                self._pending.pop(stream_id, None)
                raise _event_error(event)
        raise ResponsesWebSocketError("event_limit_exceeded")


def _load_websocket_connector() -> Callable[..., Any]:
    try:
        from websockets.sync.client import connect
    except ImportError as exc:
        raise RuntimeError(
            "Responses WebSocket mode requires websockets>=12"
        ) from exc
    return connect


def _responses_websocket_url(base_url: str) -> str:
    parsed = urlsplit(base_url)
    scheme = "wss" if parsed.scheme == "https" else "ws"
    path = parsed.path.rstrip("/")
    if not path.endswith("/responses"):
        path += "/responses"
    return urlunsplit((scheme, parsed.netloc, path, "", ""))


def _validate_stream_id(stream_id: str) -> None:
    if not isinstance(stream_id, str) or _STREAM_ID_PATTERN.fullmatch(stream_id) is None:
        raise ValueError(
            "stream_id must be 1-256 letters, numbers, underscores, hyphens or periods"
        )


def _validate_websocket_beta_header(value: str) -> str:
    if (
        not isinstance(value, str)
        or not 1 <= len(value) <= 256
        or value != value.strip()
        or any(not 0x20 <= ord(character) <= 0x7E for character in value)
    ):
        raise ValueError(
            "websocket_beta_header must be 1-256 visible ASCII characters "
            "without edge spaces"
        )
    return value


def _decode_event(raw: bytes) -> Mapping[str, Any]:
    try:
        event = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ResponsesWebSocketError("invalid_json_event") from exc
    if not isinstance(event, Mapping):
        raise ResponsesWebSocketError("invalid_event_shape")
    return event


def _event_error(event: Mapping[str, Any]) -> ResponsesWebSocketError:
    error = event.get("error")
    response = event.get("response")
    if not isinstance(error, Mapping) and isinstance(response, Mapping):
        error = response.get("error")
    code = "provider_error"
    if isinstance(error, Mapping):
        candidate = error.get("code") or error.get("type")
        if isinstance(candidate, str):
            code = candidate
    status = event.get("status")
    return ResponsesWebSocketError(
        code,
        stream_id=(
            event.get("stream_id")
            if isinstance(event.get("stream_id"), str)
            else None
        ),
        status=status if isinstance(status, int) else None,
    )


def _safe_error_code(value: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9_.-]", "_", value)[:80]
    return sanitized or "provider_error"


def _connection_error_metadata(exc: Exception) -> dict[str, Any]:
    """Return non-message diagnostics safe for persisted request evidence."""

    metadata: dict[str, Any] = {"exception_type": type(exc).__name__[:80]}
    close_code = getattr(exc, "code", None)
    received = getattr(exc, "rcvd", None)
    if close_code is None and received is not None:
        close_code = getattr(received, "code", None)
    if isinstance(close_code, int):
        metadata["close_code"] = close_code
    return metadata
