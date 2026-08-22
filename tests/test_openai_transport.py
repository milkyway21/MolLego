"""Deterministic Stage-1 prompts and OpenAI-compatible HTTP transport tests."""

from __future__ import annotations

import io
import json
from urllib.error import HTTPError, URLError

import pytest

from molego.planner.openai_transport import (
    OpenAICompatibleTransport,
    ProviderWireBudgetExceeded,
    PocketPromptV1,
    StructuredProviderResponse,
)


def _payload():
    return {
        "protocol_version": "1.0",
        "phase": "propose",
        "initial_state": {"branch_id": "B0"},
        "current_state": {
            "branch_id": "B0",
            "step": 1,
            "molecule": {"canonical_smiles": "CC"},
            "pocket": {"pocket_id": "P1", "hotspots": []},
        },
        "history": [],
        "num_proposals": 2,
    }


class _Response:
    def __init__(self, data):
        self._data = json.dumps(data).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def read(self, size=-1):
        return self._data if size < 0 else self._data[:size]


class _RawResponse:
    def __init__(self, data: bytes):
        self._data = data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def read(self, size=-1):
        raise AssertionError("streaming transport must not wait for SSE EOF")

    def __iter__(self):
        return iter(self._data.splitlines(keepends=True))


def test_pocket_prompt_v1_is_deterministic_and_labeled():
    first = PocketPromptV1.render(_payload())
    second = PocketPromptV1.render(dict(reversed(list(_payload().items()))))

    assert first == second
    assert "POCKET_CONTEXT_JSON:" in first
    assert "CURRENT_MOLECULE_JSON:" in first
    assert '"pocket_id":"P1"' in first


def test_responses_surface_uses_strict_schema_and_store_false(monkeypatch):
    monkeypatch.setenv("MOLEGO_TEST_API_KEY", "do-not-log")
    calls = []

    def opener(request, timeout):
        calls.append((request, timeout))
        return _Response({
            "output": [{"content": [{"type": "output_text", "text": '{"actions":[]}'}]}]
        })

    transport = OpenAICompatibleTransport(
        base_url="https://provider.example/v1",
        model="test-model",
        api_key_env="MOLEGO_TEST_API_KEY",
        opener=opener,
    )
    assert transport.request("propose", _payload()) == {"actions": []}

    request, timeout = calls[0]
    body = json.loads(request.data)
    assert request.full_url.endswith("/responses")
    assert body["store"] is False
    assert body["text"]["format"]["strict"] is True
    assert body["text"]["format"]["schema"]["additionalProperties"] is False
    assert request.get_header("User-agent") == "MoLego/0.1"
    assert timeout > 0
    assert "do-not-log" not in json.dumps(transport.request_log)
    assert "/v1" not in json.dumps(transport.request_log)


@pytest.mark.parametrize("user_agent", ["", " leading", "trailing ", "bad\r\nvalue"])
def test_provider_user_agent_rejects_unsafe_values(user_agent):
    with pytest.raises(ValueError, match="user_agent"):
        OpenAICompatibleTransport(
            base_url="https://provider.example/v1",
            model="test-model",
            api_key_env="MOLEGO_TEST_API_KEY",
            user_agent=user_agent,
        )


@pytest.mark.parametrize(
    "base_url",
    [
        "file:///tmp/provider",
        "https://user:secret@provider.example/v1",
        "https://provider.example/v1?tenant=secret",
        "http://provider.example/v1",
    ],
)
def test_provider_url_rejects_unsafe_forms_by_default(base_url):
    with pytest.raises(ValueError):
        OpenAICompatibleTransport(
            base_url=base_url,
            model="test-model",
            api_key_env="MOLEGO_TEST_API_KEY",
        )


def test_provider_url_allows_loopback_http_or_explicit_override():
    loopback = OpenAICompatibleTransport(
        base_url="http://127.0.0.1:8000/v1",
        model="test-model",
        api_key_env="MOLEGO_TEST_API_KEY",
    )
    explicit = OpenAICompatibleTransport(
        base_url="http://provider.example/v1",
        model="test-model",
        api_key_env="MOLEGO_TEST_API_KEY",
        allow_insecure_http=True,
    )

    assert loopback.base_url == "http://127.0.0.1:8000/v1"
    assert explicit.base_url == "http://provider.example/v1"


def test_structured_request_uses_caller_prompt_schema_and_name(monkeypatch):
    monkeypatch.setenv("MOLEGO_TEST_API_KEY", "do-not-log")
    calls = []

    def opener(request, timeout):
        calls.append(request)
        return _Response({
            "output": [{"content": [{"type": "output_text", "text": '{"ok":true}'}]}]
        })

    transport = OpenAICompatibleTransport(
        base_url="https://provider.example/v1",
        model="test-model",
        api_key_env="MOLEGO_TEST_API_KEY",
        opener=opener,
    )
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }

    assert transport.request_structured(
        "decide", "EXACT_CALLER_PROMPT", schema, "molego_allai_test"
    ) == {"ok": True}
    body = json.loads(calls[0].data)
    assert body["input"][0]["content"][0]["text"] == "EXACT_CALLER_PROMPT"
    assert body["text"]["format"]["name"] == "molego_allai_test"
    assert body["text"]["format"]["schema"] == schema


def test_background_responses_poll_until_structured_result(monkeypatch):
    monkeypatch.setenv("MOLEGO_TEST_API_KEY", "never-log-this")
    calls = []

    def opener(request, timeout):
        calls.append((request, timeout))
        if request.get_method() == "POST":
            return _Response({
                "id": "resp_background_private",
                "status": "in_progress",
                "output": [],
            })
        return _Response({
            "id": "resp_background_private",
            "status": "completed",
            "output": [{
                "content": [{"type": "output_text", "text": '{"ok":true}'}]
            }],
        })

    transport = OpenAICompatibleTransport(
        base_url="https://provider.example/v1",
        model="test-model",
        api_key_env="MOLEGO_TEST_API_KEY",
        allow_chat_fallback=False,
        background=True,
        background_poll_interval_seconds=0.001,
        background_max_wait_seconds=1.0,
        opener=opener,
    )
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }

    assert transport.request_structured(
        "propose", "prompt", schema, "molego_background_v1"
    ) == {"ok": True}
    assert [request.get_method() for request, _timeout in calls] == ["POST", "GET"]
    assert json.loads(calls[0][0].data)["background"] is True
    assert json.loads(calls[0][0].data)["store"] is True
    assert transport.background_poll_count == 1
    serialized_log = json.dumps(transport.request_log)
    assert "resp_background_private" not in serialized_log
    assert "never-log-this" not in serialized_log


def test_streaming_responses_extract_completed_structured_result(monkeypatch):
    monkeypatch.setenv("MOLEGO_TEST_API_KEY", "never-log-this")
    calls = []
    completed = {
        "type": "response.completed",
        "response": {
            "id": "resp_stream_private",
            "status": "completed",
            "output": [{
                "content": [{"type": "output_text", "text": '{"ok":true}'}]
            }],
        },
    }
    event_stream = (
        b"event: response.created\n"
        b'data: {"type":"response.created"}\n\n'
        + b"event: response.completed\n"
        + b"data: "
        + json.dumps(completed).encode()
        + b"\n\ndata: [DONE]\n\n"
    )

    def opener(request, timeout):
        calls.append((request, timeout))
        return _RawResponse(event_stream)

    transport = OpenAICompatibleTransport(
        base_url="https://provider.example/v1",
        model="test-model",
        api_key_env="MOLEGO_TEST_API_KEY",
        allow_chat_fallback=False,
        stream=True,
        opener=opener,
    )
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }

    assert transport.request_structured(
        "propose", "prompt", schema, "molego_stream_v1"
    ) == {"ok": True}
    assert json.loads(calls[0][0].data)["stream"] is True
    assert transport.request_log[0]["stream_event_counts"] == {
        "response.completed": 1,
        "response.created": 1,
    }
    serialized_log = json.dumps(transport.request_log)
    assert "resp_stream_private" not in serialized_log
    assert "never-log-this" not in serialized_log


def test_stateful_responses_request_carries_parent_and_returns_response_id(
    monkeypatch,
):
    monkeypatch.setenv("MOLEGO_TEST_API_KEY", "do-not-log")
    calls = []

    def opener(request, timeout):
        calls.append(request)
        return _Response({
            "id": "resp_child_private",
            "model": "gpt-5.6-luna-2026-07-30",
            "reasoning": {"effort": "max"},
            "usage": {"input_tokens": 17, "output_tokens": 9},
            "output": [{
                "content": [{"type": "output_text", "text": '{"ok":true}'}]
            }],
        })

    transport = OpenAICompatibleTransport(
        base_url="https://provider.example/v1",
        model="gpt-5.6-luna",
        api_key_env="MOLEGO_TEST_API_KEY",
        reasoning_effort="max",
        max_output_tokens=2048,
        opener=opener,
    )
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }

    result = transport.request_structured_with_state(
        "provider_smoke",
        "Return the inherited context marker.",
        schema,
        "molego_provider_smoke_v1",
        previous_response_id="resp_parent_private",
        store=True,
    )

    assert result == StructuredProviderResponse(
        response_id="resp_child_private",
        payload={"ok": True},
        model="gpt-5.6-luna-2026-07-30",
        usage={"input_tokens": 17, "output_tokens": 9},
        reasoning={"effort": "max"},
    )
    body = json.loads(calls[0].data)
    assert body["previous_response_id"] == "resp_parent_private"
    assert body["store"] is True
    assert body["reasoning"] == {"effort": "max"}
    assert body["max_output_tokens"] == 2048
    serialized_log = json.dumps(transport.request_log)
    assert "resp_parent_private" not in serialized_log
    assert "resp_child_private" not in serialized_log


def test_client_history_request_sends_prior_turns_once(monkeypatch):
    monkeypatch.setenv("MOLEGO_TEST_API_KEY", "do-not-log")
    calls = []

    def opener(request, timeout):
        calls.append(request)
        return _Response({
            "id": "resp_history_private",
            "output": [{
                "content": [{"type": "output_text", "text": '{"ok":true}'}]
            }],
        })

    transport = OpenAICompatibleTransport(
        base_url="https://provider.example/v1",
        model="gpt-5.6-luna",
        api_key_env="MOLEGO_TEST_API_KEY",
        opener=opener,
    )
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }

    result = transport.request_structured_with_history(
        "decide",
        "RESULTS_ONLY",
        schema,
        "molego_history_v1",
        history=(
            {"role": "user", "content": "POCKET_ONCE"},
            {"role": "assistant", "content": '{"actions":[]}'},
        ),
    )

    assert result == {"ok": True}
    body = json.loads(calls[0].data)
    assert body["input"] == [
        {"role": "user", "content": [
            {"type": "input_text", "text": "POCKET_ONCE"}
        ]},
        {"role": "assistant", "content": [
            {"type": "output_text", "text": '{"actions":[]}'}
        ]},
        {"role": "user", "content": [
            {"type": "input_text", "text": "RESULTS_ONLY"}
        ]},
    ]


def test_stateful_responses_request_requires_response_id(monkeypatch):
    monkeypatch.setenv("MOLEGO_TEST_API_KEY", "secret")
    transport = OpenAICompatibleTransport(
        base_url="https://provider.example/v1",
        model="gpt-5.6-luna",
        api_key_env="MOLEGO_TEST_API_KEY",
        opener=lambda *_args, **_kwargs: _Response({
            "output": [{
                "content": [{"type": "output_text", "text": '{"ok":true}'}]
            }]
        }),
    )
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }

    with pytest.raises(RuntimeError, match="response id"):
        transport.request_structured_with_state(
            "provider_smoke", "prompt", schema, "provider_smoke_v1"
        )


def test_reasoning_effort_is_strictly_validated():
    with pytest.raises(ValueError, match="reasoning_effort"):
        OpenAICompatibleTransport(
            base_url="https://provider.example/v1",
            model="gpt-5.6-luna",
            api_key_env="MOLEGO_TEST_API_KEY",
            reasoning_effort="maximum",
        )


def test_chat_fallback_is_local_and_configurable(monkeypatch):
    monkeypatch.setenv("MOLEGO_TEST_API_KEY", "secret")
    urls = []

    def opener(request, timeout):
        urls.append(request.full_url)
        if request.full_url.endswith("/responses"):
            raise HTTPError(request.full_url, 404, "missing", {}, io.BytesIO())
        return _Response({"choices": [{"message": {"content": '{"actions":[]}'}}]})

    transport = OpenAICompatibleTransport(
        base_url="https://provider.example/v1/",
        model="test-model",
        api_key_env="MOLEGO_TEST_API_KEY",
        allow_chat_fallback=True,
        opener=opener,
    )
    assert transport.request("propose", _payload()) == {"actions": []}
    assert urls == [
        "https://provider.example/v1/responses",
        "https://provider.example/v1/chat/completions",
    ]


def test_missing_key_and_oversized_response_are_bounded(monkeypatch):
    monkeypatch.delenv("MOLEGO_MISSING_KEY", raising=False)
    transport = OpenAICompatibleTransport(
        base_url="https://provider.example/v1",
        model="test-model",
        api_key_env="MOLEGO_MISSING_KEY",
        opener=lambda *_args, **_kwargs: _Response({}),
    )
    with pytest.raises(RuntimeError, match="environment variable"):
        transport.request("propose", _payload())

    monkeypatch.setenv("MOLEGO_MISSING_KEY", "secret")
    transport = OpenAICompatibleTransport(
        base_url="https://provider.example/v1",
        model="test-model",
        api_key_env="MOLEGO_MISSING_KEY",
        max_response_bytes=64,
        opener=lambda *_args, **_kwargs: _Response({"padding": "x" * 100}),
    )
    with pytest.raises(RuntimeError, match="too large"):
        transport.request("propose", _payload())


def test_transient_http_errors_retry_with_sanitized_metadata(monkeypatch):
    monkeypatch.setenv("MOLEGO_TEST_API_KEY", "never-record-this")
    calls = 0

    def opener(request, timeout):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise HTTPError(request.full_url, 503, "busy", {}, io.BytesIO())
        return _Response({
            "output": [{"content": [{"type": "output_text", "text": '{"actions":[]}'}]}]
        })

    transport = OpenAICompatibleTransport(
        base_url="https://provider.example/v1",
        model="test-model",
        api_key_env="MOLEGO_TEST_API_KEY",
        max_retries=1,
        opener=opener,
    )
    assert transport.request("propose", _payload()) == {"actions": []}
    assert calls == 2
    assert transport.request_log[0]["http_status"] == 503
    assert "never-record-this" not in json.dumps(transport.request_log)


def test_http_error_log_keeps_safe_fields_but_hashes_provider_message(monkeypatch):
    monkeypatch.setenv("MOLEGO_TEST_API_KEY", "never-record-this")
    error_body = json.dumps({
        "error": {
            "type": "invalid_request_error",
            "code": "unsupported_parameter",
            "param": "text.format.schema.maxItems",
            "message": (
                "private provider detail: background mode is not supported; "
                "must not be logged"
            ),
        }
    }).encode()

    def opener(request, timeout):
        raise HTTPError(request.full_url, 400, "bad", {}, io.BytesIO(error_body))

    transport = OpenAICompatibleTransport(
        base_url="https://provider.example/v1",
        model="test-model",
        api_key_env="MOLEGO_TEST_API_KEY",
        allow_chat_fallback=False,
        max_retries=0,
        opener=opener,
    )
    with pytest.raises(RuntimeError, match="400"):
        transport.request("propose", _payload())

    evidence = transport.request_log[0]
    assert evidence["provider_error_type"] == "invalid_request_error"
    assert evidence["provider_error_code"] == "unsupported_parameter"
    assert evidence["provider_error_param"] == "text.format.schema.maxItems"
    assert evidence["provider_error_categories"] == [
        "background", "unsupported"
    ]
    assert evidence["provider_error_message_sha256"]
    assert "private provider detail" not in json.dumps(evidence)


def test_wire_budget_counts_network_retries_and_stops_before_next_attempt(monkeypatch):
    monkeypatch.setenv("MOLEGO_TEST_API_KEY", "never-record-this")
    calls = 0

    def opener(request, timeout):
        nonlocal calls
        calls += 1
        raise URLError("private network detail")

    transport = OpenAICompatibleTransport(
        base_url="https://provider.example/v1",
        model="test-model",
        api_key_env="MOLEGO_TEST_API_KEY",
        max_retries=3,
        max_wire_attempts=2,
        opener=opener,
    )

    with pytest.raises(ProviderWireBudgetExceeded):
        transport.request("propose", _payload())

    assert calls == 2
    assert transport.wire_attempt_count == 2
    assert [item["outcome"] for item in transport.request_log] == [
        "NETWORK_ERROR", "NETWORK_ERROR"
    ]
    serialized = json.dumps(transport.request_log)
    assert "private network detail" not in serialized
    assert "never-record-this" not in serialized
