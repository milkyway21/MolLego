"""Deterministic Stage-1 prompts and OpenAI-compatible HTTP transport tests."""

from __future__ import annotations

import io
import json
from urllib.error import HTTPError

import pytest

from molego.planner.openai_transport import (
    OpenAICompatibleTransport,
    PocketPromptV1,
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
    assert timeout > 0
    assert "do-not-log" not in json.dumps(transport.request_log)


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
