"""Responses WebSocket multiplexing and branch-lineage transport tests."""

from __future__ import annotations

import json

import pytest

from molego.planner.openai_transport import StructuredProviderResponse
from molego.planner.responses_websocket import ResponsesWebSocketTransport


_SCHEMA = {
    "type": "object",
    "properties": {"marker": {"type": "string"}},
    "required": ["marker"],
    "additionalProperties": False,
}


def _completed(response_id: str, marker: str) -> str:
    return json.dumps({
        "type": "response.completed",
        "response": {
            "id": response_id,
            "model": "gpt-5.6-luna-2026-07-30",
            "reasoning": {"effort": "max"},
            "usage": {"input_tokens": 12, "output_tokens": 5},
            "output": [{
                "content": [{
                    "type": "output_text",
                    "text": json.dumps({"marker": marker}),
                }]
            }],
        },
    })


class _FakeSocket:
    def __init__(self, events: list[str]) -> None:
        self.events = list(events)
        self.sent: list[str] = []

    def send(self, message: str) -> None:
        self.sent.append(message)

    def recv(self, timeout: float | None = None) -> str:
        assert timeout is not None
        return self.events.pop(0)


class _ConnectionContext:
    def __init__(self, socket: _FakeSocket) -> None:
        self.socket = socket

    def __enter__(self) -> _FakeSocket:
        return self.socket

    def __exit__(self, *_args) -> None:
        return None


def test_websocket_request_uses_responses_event_and_sanitized_log(monkeypatch):
    monkeypatch.setenv("MOLEGO_TEST_API_KEY", "never-log-this")
    socket = _FakeSocket([_completed("resp_root_private", "ROOT")])
    connect_calls = []

    def connector(uri, **kwargs):
        connect_calls.append((uri, kwargs))
        return _ConnectionContext(socket)

    transport = ResponsesWebSocketTransport(
        base_url="https://provider.example/v1",
        model="gpt-5.6-luna",
        api_key_env="MOLEGO_TEST_API_KEY",
        reasoning_effort="max",
        connector=connector,
    )
    with transport.open() as session:
        session.send_structured(
            phase="root",
            stream_id="root",
            prompt="Remember the root marker.",
            schema=_SCHEMA,
            schema_name="molego_ws_root_v1",
        )
        result = session.receive_structured({"root"})

    assert result == {
        "root": StructuredProviderResponse(
            response_id="resp_root_private",
            payload={"marker": "ROOT"},
            model="gpt-5.6-luna-2026-07-30",
            usage={"input_tokens": 12, "output_tokens": 5},
            reasoning={"effort": "max"},
        )
    }
    uri, connect_kwargs = connect_calls[0]
    assert uri == "wss://provider.example/v1/responses"
    assert connect_kwargs["additional_headers"]["Authorization"] == (
        "Bearer never-log-this"
    )
    assert connect_kwargs["additional_headers"]["OpenAI-Beta"] == (
        "responses_websockets=2026-02-06"
    )
    assert connect_kwargs["user_agent_header"] == "MoLego/0.1"
    body = json.loads(socket.sent[0])
    assert body["type"] == "response.create"
    assert "stream_id" not in body
    assert body["store"] is False
    assert body["reasoning"] == {"effort": "max"}
    assert "stream" not in body
    assert "background" not in body
    serialized_log = json.dumps(transport.request_log)
    assert "never-log-this" not in serialized_log
    assert "resp_root_private" not in serialized_log


def test_websocket_exposes_structured_transport_boundary(monkeypatch):
    monkeypatch.setenv("MOLEGO_TEST_API_KEY", "never-log-this")
    socket = _FakeSocket([_completed("resp_structured_private", "READY")])
    transport = ResponsesWebSocketTransport(
        base_url="https://provider.example/v1",
        model="gpt-5.6-luna",
        api_key_env="MOLEGO_TEST_API_KEY",
        connector=lambda *_args, **_kwargs: _ConnectionContext(socket),
    )

    result = transport.request_structured(
        "propose", "structured prompt", _SCHEMA, "molego_allai_propose_v1"
    )

    assert result == {"marker": "READY"}
    assert transport.wire_attempt_count == 1
    assert json.loads(socket.sent[0])["type"] == "response.create"
    assert "never-log-this" not in json.dumps(transport.request_log)


def test_websocket_structured_boundary_retries_connection_failure(monkeypatch):
    monkeypatch.setenv("MOLEGO_TEST_API_KEY", "never-log-this")
    socket = _FakeSocket([_completed("resp_retry_private", "READY")])
    calls = 0

    def connector(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("private connection detail")
        return _ConnectionContext(socket)

    transport = ResponsesWebSocketTransport(
        base_url="https://provider.example/v1",
        model="gpt-5.6-luna",
        api_key_env="MOLEGO_TEST_API_KEY",
        max_retries=1,
        connector=connector,
    )

    assert transport.request_structured(
        "propose", "structured prompt", _SCHEMA, "molego_allai_propose_v1"
    ) == {"marker": "READY"}
    assert calls == 2
    assert transport.wire_attempt_count == 2
    assert transport.request_log[0]["exception_type"] == "OSError"
    serialized_log = json.dumps(transport.request_log)
    assert "private connection detail" not in serialized_log
    assert "never-log-this" not in serialized_log


@pytest.mark.parametrize("user_agent", ["", " leading", "trailing ", "bad\nvalue"])
def test_websocket_user_agent_rejects_unsafe_values(user_agent):
    with pytest.raises(ValueError, match="user_agent"):
        ResponsesWebSocketTransport(
            base_url="https://provider.example/v1",
            model="gpt-5.6-luna",
            api_key_env="MOLEGO_TEST_API_KEY",
            user_agent=user_agent,
        )


@pytest.mark.parametrize(
    "beta_header", ["", " leading", "trailing ", "bad\r\nvalue"]
)
def test_websocket_beta_header_rejects_unsafe_values(beta_header):
    with pytest.raises(ValueError, match="websocket_beta_header"):
        ResponsesWebSocketTransport(
            base_url="https://provider.example/v1",
            model="gpt-5.6-luna",
            api_key_env="MOLEGO_TEST_API_KEY",
            websocket_beta_header=beta_header,
        )


def test_websocket_can_fork_one_parent_into_two_sequential_lineages(monkeypatch):
    monkeypatch.setenv("MOLEGO_TEST_API_KEY", "secret")
    socket = _FakeSocket([
        _completed("resp_root", "ROOT"),
        _completed("resp_a", "A"),
        _completed("resp_b", "B"),
    ])
    transport = ResponsesWebSocketTransport(
        base_url="https://provider.example/v1",
        model="gpt-5.6-luna",
        api_key_env="MOLEGO_TEST_API_KEY",
        connector=lambda *_args, **_kwargs: _ConnectionContext(socket),
    )

    with transport.open() as session:
        session.send_structured(
            phase="root", stream_id="root", prompt="root",
            schema=_SCHEMA, schema_name="root_v1",
        )
        root = session.receive_structured({"root"})["root"]
        session.send_structured(
            phase="fork", stream_id="branch_a", prompt="A",
            schema=_SCHEMA, schema_name="branch_v1",
            previous_response_id=root.response_id,
        )
        branch_a = session.receive_structured({"branch_a"})["branch_a"]
        session.send_structured(
            phase="fork", stream_id="branch_b", prompt="B",
            schema=_SCHEMA, schema_name="branch_v1",
            previous_response_id=root.response_id,
        )
        branch_b = session.receive_structured({"branch_b"})["branch_b"]

    assert branch_a.payload == {"marker": "A"}
    assert branch_b.payload == {"marker": "B"}
    fork_bodies = [json.loads(item) for item in socket.sent[1:]]
    assert all("stream_id" not in item for item in fork_bodies)
    assert {item["previous_response_id"] for item in fork_bodies} == {
        "resp_root"
    }


def test_websocket_rejects_invalid_stream_ids_and_duplicate_inflight(monkeypatch):
    monkeypatch.setenv("MOLEGO_TEST_API_KEY", "secret")
    socket = _FakeSocket([])
    transport = ResponsesWebSocketTransport(
        base_url="https://provider.example/v1",
        model="gpt-5.6-luna",
        api_key_env="MOLEGO_TEST_API_KEY",
        connector=lambda *_args, **_kwargs: _ConnectionContext(socket),
    )

    with transport.open() as session:
        with pytest.raises(ValueError, match="stream_id"):
            session.send_structured(
                phase="root", stream_id="bad stream", prompt="root",
                schema=_SCHEMA, schema_name="root_v1",
            )
        session.send_structured(
            phase="root", stream_id="root", prompt="root",
            schema=_SCHEMA, schema_name="root_v1",
        )
        with pytest.raises(RuntimeError, match="in flight"):
            session.send_structured(
                phase="independent", stream_id="independent", prompt="other lane",
                schema=_SCHEMA, schema_name="root_v1",
            )
