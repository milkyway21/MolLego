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
    StructuredProviderResponse,
    _REASONING_EFFORTS,
    _DEFAULT_USER_AGENT,
    _validate_base_url,
    _validate_response_id,
    _validate_user_agent,
)


_STREAM_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,256}$")


class _WebSocket(Protocol):
    def send(self, message: str) -> None: ...

    def recv(self, timeout: float | None = None) -> str | bytes: ...


class ResponsesWebSocketError(RuntimeError):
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
    """Open one Responses socket and multiplex branch-local conversations."""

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
        allow_insecure_http: bool = False,
        user_agent: str = _DEFAULT_USER_AGENT,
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
        if not 0 < timeout_seconds <= 300:
            raise ValueError("timeout_seconds must be in (0, 300]")
        if min(max_request_bytes, max_response_bytes) < 64:
            raise ValueError("request/response limits must be at least 64 bytes")
        if not 1 <= max_events_per_drain <= 100_000:
            raise ValueError("max_events_per_drain must be in [1, 100000]")
        user_agent = _validate_user_agent(user_agent)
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
        self.user_agent = user_agent
        self._connector = connector
        self.request_log: list[dict[str, Any]] = []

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
            additional_headers={"Authorization": f"Bearer {api_key}"},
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
        self._completed: dict[str, StructuredProviderResponse] = {}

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
        """Start a structured response on one ordered WebSocket lane."""

        _validate_stream_id(stream_id)
        _validate_response_id(previous_response_id)
        if stream_id in self._pending:
            raise RuntimeError(f"stream {stream_id!r} already has a response in flight")
        if not phase or not prompt or not schema_name:
            raise ValueError("phase, prompt and schema_name are required")
        body: dict[str, Any] = {
            "type": "response.create",
            "stream_id": stream_id,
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
        """Drain interleaved events until all requested lanes finish."""

        expected = set(stream_ids)
        if not expected:
            raise ValueError("at least one stream_id is required")
        for stream_id in expected:
            _validate_stream_id(stream_id)
            if stream_id not in self._pending and stream_id not in self._completed:
                raise RuntimeError(f"stream {stream_id!r} has no response in flight")
        results = {
            stream_id: self._completed.pop(stream_id)
            for stream_id in tuple(expected)
            if stream_id in self._completed
        }
        for _ in range(self.max_events_per_drain):
            if set(results) == expected:
                return results
            raw = self.websocket.recv(timeout=self.timeout_seconds)
            encoded = raw.encode("utf-8") if isinstance(raw, str) else raw
            if not isinstance(encoded, bytes):
                raise ResponsesWebSocketError("invalid_event_type")
            if len(encoded) > self.max_response_bytes:
                raise ResponsesWebSocketError("event_too_large")
            event = _decode_event(encoded)
            stream_id = event.get("stream_id")
            event_type = event.get("type")
            if event_type == "error":
                raise _event_error(event)
            if not isinstance(stream_id, str) or stream_id not in self._pending:
                continue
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
                if stream_id in expected:
                    results[stream_id] = parsed
                else:
                    self._completed[stream_id] = parsed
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
