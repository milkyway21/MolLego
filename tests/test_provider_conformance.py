"""Provider conversation conformance orchestration tests."""

from __future__ import annotations

import json

from molego.planner.openai_transport import StructuredProviderResponse
from molego.planner.provider_conformance import (
    ConversationProbeTokens,
    run_provider_conversation_conformance,
)


def _response(response_id: str, payload: dict) -> StructuredProviderResponse:
    return StructuredProviderResponse(
        response_id=response_id,
        payload=payload,
        model="gpt-5.6-luna-2026-07-30",
        usage={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        reasoning={"effort": "max"},
    )


class _HTTPTransport:
    def __init__(self) -> None:
        self.calls = []
        self.request_log = [{"surface": "responses", "status": 200}]

    def request_structured_with_state(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return _response(
            "resp_http_private", {"status": "ok", "wire_api": "responses"}
        )


class _Session:
    def __init__(self, tokens: ConversationProbeTokens) -> None:
        self.tokens = tokens
        self.sent = []
        self.receive_count = 0

    def send_structured(self, **kwargs) -> None:
        self.sent.append(kwargs)

    def receive_structured(self, stream_ids):
        self.receive_count += 1
        if self.receive_count == 1:
            assert set(stream_ids) == {"root"}
            return {
                "root": _response("resp_root_private", {
                    "conversation": "root",
                    "root_token": self.tokens.root,
                    "branch_token": None,
                    "sibling_token": None,
                }),
            }
        if self.receive_count == 2:
            assert set(stream_ids) == {"independent"}
            return {
                "independent": _response("resp_independent_private", {
                    "conversation": "independent",
                    "root_token": None,
                    "branch_token": None,
                    "sibling_token": None,
                }),
            }
        if self.receive_count == 3:
            assert set(stream_ids) == {"branch_a"}
            return {
                "branch_a": _response("resp_branch_a_private", {
                    "conversation": "branch_a",
                    "root_token": self.tokens.root,
                    "branch_token": self.tokens.branch_a,
                    "sibling_token": None,
                }),
            }
        if self.receive_count == 4:
            assert set(stream_ids) == {"branch_b"}
            return {
                "branch_b": _response("resp_branch_b_private", {
                    "conversation": "branch_b",
                    "root_token": self.tokens.root,
                    "branch_token": self.tokens.branch_b,
                    "sibling_token": None,
                }),
            }
        if self.receive_count == 5:
            assert set(stream_ids) == {"branch_a"}
            return {"branch_a": _response("resp_follow_a_private", {
                "conversation": "branch_a",
                "root_token": self.tokens.root,
                "branch_token": self.tokens.branch_a,
                "sibling_token": None,
            })}
        assert set(stream_ids) == {"branch_b"}
        return {"branch_b": _response("resp_follow_b_private", {
                "conversation": "branch_b",
                "root_token": self.tokens.root,
                "branch_token": self.tokens.branch_b,
                "sibling_token": None,
            })}


class _OpenSession:
    def __init__(self, session: _Session) -> None:
        self.session = session

    def __enter__(self) -> _Session:
        return self.session

    def __exit__(self, *_args) -> None:
        return None


class _WebSocketTransport:
    def __init__(self, session: _Session) -> None:
        self.session = session
        self.request_log = [{"surface": "responses_websocket", "status": "ok"}]

    def open(self) -> _OpenSession:
        return _OpenSession(self.session)


def test_conformance_runs_independent_forked_and_branch_followup_dialogues():
    tokens = ConversationProbeTokens.from_seed("EXP-018-test")
    http = _HTTPTransport()
    session = _Session(tokens)
    websocket = _WebSocketTransport(session)

    report = run_provider_conversation_conformance(
        http_transport=http,
        websocket_transport=websocket,
        tokens=tokens,
    )

    assert report["success"] is True
    assert all(report["checks"].values())
    assert set(report["reasoning_effort_observed"].values()) == {"max"}
    assert http.calls[0][1]["store"] is False
    sent = session.sent
    assert [item["stream_id"] for item in sent] == [
        "root", "independent", "branch_a", "branch_b", "branch_a", "branch_b"
    ]
    assert sent[2]["previous_response_id"] == "resp_root_private"
    assert sent[3]["previous_response_id"] == "resp_root_private"
    assert sent[4]["previous_response_id"] == "resp_branch_a_private"
    assert sent[5]["previous_response_id"] == "resp_branch_b_private"
    serialized = json.dumps(report)
    for secret_value in (
        tokens.root,
        tokens.branch_a,
        tokens.branch_b,
        "resp_http_private",
        "resp_root_private",
        "resp_branch_a_private",
        "resp_branch_b_private",
    ):
        assert secret_value not in serialized


def test_conformance_marks_cross_branch_context_leak_as_failure():
    tokens = ConversationProbeTokens.from_seed("EXP-018-leak")
    session = _Session(tokens)
    original_receive = session.receive_structured

    def receive_with_leak(stream_ids):
        result = original_receive(stream_ids)
        if session.receive_count == 5:
            leaked = result["branch_a"]
            result["branch_a"] = StructuredProviderResponse(
                response_id=leaked.response_id,
                payload={**leaked.payload, "sibling_token": tokens.branch_b},
                model=leaked.model,
                usage=leaked.usage,
            )
        return result

    session.receive_structured = receive_with_leak
    report = run_provider_conversation_conformance(
        http_transport=_HTTPTransport(),
        websocket_transport=_WebSocketTransport(session),
        tokens=tokens,
    )

    assert report["success"] is False
    assert report["checks"]["websocket_branch_isolation"] is False
