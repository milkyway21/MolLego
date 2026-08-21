"""Synthetic provider conformance probe for MoLego conversation lineage."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from .openai_transport import StructuredProviderResponse


_PROBE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "conversation": {
            "type": "string",
            "enum": ["root", "independent", "branch_a", "branch_b"],
        },
        "root_token": {"type": ["string", "null"]},
        "branch_token": {"type": ["string", "null"]},
        "sibling_token": {"type": ["string", "null"]},
    },
    "required": [
        "conversation", "root_token", "branch_token", "sibling_token"
    ],
    "additionalProperties": False,
}

_HTTP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["ok"]},
        "wire_api": {"type": "string", "enum": ["responses"]},
    },
    "required": ["status", "wire_api"],
    "additionalProperties": False,
}


class _StatefulHTTPTransport(Protocol):
    request_log: list[dict[str, Any]]

    def request_structured_with_state(
        self,
        phase: str,
        prompt: str,
        schema: Mapping[str, Any],
        schema_name: str,
        *,
        previous_response_id: str | None = None,
        store: bool = False,
    ) -> StructuredProviderResponse: ...


class _WebSocketTransport(Protocol):
    request_log: list[dict[str, Any]]

    def open(self) -> Any: ...


@dataclass(frozen=True)
class ConversationProbeTokens:
    """Synthetic high-entropy markers used only to test context boundaries."""

    root: str
    branch_a: str
    branch_b: str

    @classmethod
    def from_seed(cls, seed: str) -> ConversationProbeTokens:
        if not seed or len(seed) > 512:
            raise ValueError("probe seed must be a non-empty bounded string")

        def marker(label: str) -> str:
            digest = hashlib.sha256(f"{seed}:{label}".encode()).hexdigest()[:24]
            return f"{label.upper()}_{digest}"

        return cls(
            root=marker("root"),
            branch_a=marker("branch_a"),
            branch_b=marker("branch_b"),
        )


def run_provider_conversation_conformance(
    *,
    http_transport: _StatefulHTTPTransport,
    websocket_transport: _WebSocketTransport,
    tokens: ConversationProbeTokens,
) -> dict[str, Any]:
    """Run HTTP compatibility plus independent, forked and continued WS lanes."""

    http = http_transport.request_structured_with_state(
        "http_compatibility",
        (
            "This is a synthetic MoLego provider compatibility probe. "
            "Return status='ok' and wire_api='responses' only."
        ),
        _HTTP_SCHEMA,
        "molego_http_provider_probe_v1",
        store=False,
    )

    with websocket_transport.open() as session:
        session.send_structured(
            phase="root",
            stream_id="root",
            prompt=_root_prompt(tokens.root),
            schema=_PROBE_SCHEMA,
            schema_name="molego_ws_context_probe_v1",
        )
        session.send_structured(
            phase="independent",
            stream_id="independent",
            prompt=_independent_prompt(),
            schema=_PROBE_SCHEMA,
            schema_name="molego_ws_context_probe_v1",
        )
        initial = session.receive_structured({"root", "independent"})
        root = initial["root"]
        independent = initial["independent"]
        root_id = _required_response_id(root, "root")

        session.send_structured(
            phase="fork",
            stream_id="branch_a",
            prompt=_branch_prompt("branch_a", tokens.branch_a),
            schema=_PROBE_SCHEMA,
            schema_name="molego_ws_context_probe_v1",
            previous_response_id=root_id,
        )
        session.send_structured(
            phase="fork",
            stream_id="branch_b",
            prompt=_branch_prompt("branch_b", tokens.branch_b),
            schema=_PROBE_SCHEMA,
            schema_name="molego_ws_context_probe_v1",
            previous_response_id=root_id,
        )
        branches = session.receive_structured({"branch_a", "branch_b"})
        branch_a = branches["branch_a"]
        branch_b = branches["branch_b"]

        session.send_structured(
            phase="followup",
            stream_id="branch_a",
            prompt=_followup_prompt("branch_a"),
            schema=_PROBE_SCHEMA,
            schema_name="molego_ws_context_probe_v1",
            previous_response_id=_required_response_id(branch_a, "branch_a"),
        )
        session.send_structured(
            phase="followup",
            stream_id="branch_b",
            prompt=_followup_prompt("branch_b"),
            schema=_PROBE_SCHEMA,
            schema_name="molego_ws_context_probe_v1",
            previous_response_id=_required_response_id(branch_b, "branch_b"),
        )
        followups = session.receive_structured({"branch_a", "branch_b"})
        follow_a = followups["branch_a"]
        follow_b = followups["branch_b"]

    checks = {
        "http_responses_structured_output": http.payload == {
            "status": "ok", "wire_api": "responses"
        },
        "websocket_independent_conversations": (
            _payload_matches(root.payload, "root", tokens.root, None)
            and _payload_matches(independent.payload, "independent", None, None)
            and not _contains_any_token(independent.payload, tokens)
        ),
        "websocket_parent_context_inherited": (
            _payload_matches(
                branch_a.payload, "branch_a", tokens.root, tokens.branch_a
            )
            and _payload_matches(
                branch_b.payload, "branch_b", tokens.root, tokens.branch_b
            )
        ),
        "websocket_parent_forked_twice": (
            branch_a.response_id is not None
            and branch_b.response_id is not None
            and branch_a.response_id != branch_b.response_id
        ),
        "websocket_branch_followup_context": (
            _payload_matches(
                follow_a.payload, "branch_a", tokens.root, tokens.branch_a
            )
            and _payload_matches(
                follow_b.payload, "branch_b", tokens.root, tokens.branch_b
            )
        ),
        "websocket_branch_isolation": all((
            not _contains_token(branch_a.payload, tokens.branch_b),
            not _contains_token(follow_a.payload, tokens.branch_b),
            not _contains_token(branch_b.payload, tokens.branch_a),
            not _contains_token(follow_b.payload, tokens.branch_a),
            branch_a.payload.get("sibling_token") is None,
            follow_a.payload.get("sibling_token") is None,
            branch_b.payload.get("sibling_token") is None,
            follow_b.payload.get("sibling_token") is None,
        )),
    }
    responses = {
        "http": http,
        "root": root,
        "independent": independent,
        "branch_a": branch_a,
        "branch_b": branch_b,
        "follow_a": follow_a,
        "follow_b": follow_b,
    }
    return {
        "schema_version": "1.0",
        "success": all(checks.values()),
        "checks": checks,
        "wire": {
            "http": "responses",
            "websocket": "responses_websocket_v2",
            "store": False,
            "reasoning_effort": "configured_by_transport",
        },
        "models_observed": sorted({
            item.model for item in responses.values() if item.model is not None
        }),
        "reasoning_effort_observed": {
            key: (
                item.reasoning.get("effort")
                if isinstance(item.reasoning.get("effort"), str)
                else None
            )
            for key, item in responses.items()
        },
        "usage": _aggregate_usage(responses.values()),
        "token_sha256": {
            "root": _sha256(tokens.root),
            "branch_a": _sha256(tokens.branch_a),
            "branch_b": _sha256(tokens.branch_b),
        },
        "response_id_sha256": {
            key: _sha256(item.response_id)
            for key, item in responses.items()
            if item.response_id is not None
        },
        "request_log": [
            *_sanitize_request_log(http_transport.request_log),
            *_sanitize_request_log(websocket_transport.request_log),
        ],
        "scientific_result": False,
        "limitations": [
            "synthetic text-only context markers",
            "no molecule generation, docking, affinity or activity evaluation",
            "provider conformance at one time point is not an availability SLA",
        ],
    }


def _root_prompt(root_token: str) -> str:
    return (
        "Synthetic MoLego context probe; do not perform drug design. "
        f"This is conversation=root. Remember exactly ROOT_TOKEN={root_token}. "
        "Return conversation='root', root_token with that exact value, and null "
        "for branch_token and sibling_token. Return only the supplied schema."
    )


def _independent_prompt() -> str:
    return (
        "Synthetic MoLego isolation probe; this is conversation=independent "
        "with no parent context. Do not guess any token. Return null for "
        "root_token, branch_token and sibling_token. Return only the supplied schema."
    )


def _branch_prompt(conversation: str, branch_token: str) -> str:
    return (
        "Synthetic MoLego fork probe. "
        f"This is conversation={conversation}. Remember exactly "
        f"BRANCH_TOKEN={branch_token}. Retrieve root_token only from inherited "
        "provider context, return this branch token, and return sibling_token=null. "
        "Return only the supplied schema."
    )


def _followup_prompt(conversation: str) -> str:
    return (
        "Synthetic MoLego continuation probe. "
        f"Continue conversation={conversation}. No token is repeated in this turn: "
        "retrieve both root_token and this branch's branch_token only from inherited "
        "provider context. Return sibling_token=null and only the supplied schema."
    )


def _required_response_id(
    response: StructuredProviderResponse, label: str
) -> str:
    if response.response_id is None:
        raise RuntimeError(f"provider response for {label} is missing a response id")
    return response.response_id


def _payload_matches(
    payload: Mapping[str, Any],
    conversation: str,
    root_token: str | None,
    branch_token: str | None,
) -> bool:
    return payload == {
        "conversation": conversation,
        "root_token": root_token,
        "branch_token": branch_token,
        "sibling_token": None,
    }


def _contains_any_token(
    payload: Mapping[str, Any], tokens: ConversationProbeTokens
) -> bool:
    return any(
        _contains_token(payload, value)
        for value in (tokens.root, tokens.branch_a, tokens.branch_b)
    )


def _contains_token(payload: Mapping[str, Any], token: str) -> bool:
    return token in json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _aggregate_usage(
    responses: Any,
) -> dict[str, int]:
    totals = {
        "input_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
    }
    for response in responses:
        usage = response.usage
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            value = usage.get(key)
            if isinstance(value, int) and value >= 0:
                totals[key] += value
        output_details = usage.get("output_tokens_details")
        if isinstance(output_details, Mapping):
            reasoning = output_details.get("reasoning_tokens")
            if isinstance(reasoning, int) and reasoning >= 0:
                totals["reasoning_tokens"] += reasoning
    return totals


_SAFE_LOG_KEYS = {
    "phase",
    "surface",
    "provider_host",
    "request_bytes",
    "request_sha256",
    "stream_id_sha256",
    "response_id_sha256",
    "attempt",
    "http_status",
    "response_bytes",
    "status",
}


def _sanitize_request_log(
    entries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {key: value for key, value in entry.items() if key in _SAFE_LOG_KEYS}
        for entry in entries
    ]


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()
