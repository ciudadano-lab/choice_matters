import asyncio
import copy
import json
import sys
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import llm_client


class FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self.payload = payload or {}
        self.text = json.dumps(self.payload)

    def json(self):
        return self.payload


def gemini_response(text="Generated narration", finish_reason="STOP", usage=None):
    return FakeResponse(200, {
        "candidates": [{
            "content": {"parts": [{"text": text}]},
            "finishReason": finish_reason,
        }],
        "usageMetadata": usage or {
            "promptTokenCount": 12,
            "candidatesTokenCount": 5,
            "thoughtsTokenCount": 3,
            "totalTokenCount": 20,
        },
    })


def groq_response(text="ok", status=200, finish_reason="stop"):
    if status != 200:
        return FakeResponse(status, {"error": {"message": "provider failure"}})
    return FakeResponse(200, {
        "choices": [{
            "message": {"content": text},
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens": 9,
            "completion_tokens": 4,
            "total_tokens": 13,
        },
    })


class SequenceClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def post(self, *args, **kwargs):
        self.calls.append((args, copy.deepcopy(kwargs)))
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


@pytest.fixture(autouse=True)
def isolate_llm_client(monkeypatch):
    monkeypatch.setattr(llm_client, "_debug_logger", None)
    monkeypatch.setattr(llm_client, "GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setattr(llm_client, "GROQ_API_KEY", "fake-groq-key")
    monkeypatch.setattr(
        llm_client,
        "_NARRATION_SEMAPHORE",
        asyncio.Semaphore(llm_client.NARRATION_MAX_CONCURRENCY),
    )
    monkeypatch.setattr(
        llm_client,
        "_PARSE_SEMAPHORE",
        asyncio.Semaphore(llm_client.PARSE_MAX_CONCURRENCY),
    )
    monkeypatch.setattr(llm_client, "GEMINI_DAILY_REQUEST_CAP", None)
    monkeypatch.setattr(llm_client, "_daily_request_count", 0)
    monkeypatch.setattr(
        llm_client,
        "_daily_request_date",
        llm_client.datetime.now(llm_client.timezone.utc).date(),
    )


def patch_client(monkeypatch, client):
    monkeypatch.setattr(
        "llm_client.httpx.AsyncClient",
        lambda **_kwargs: client,
    )


def no_sleep(monkeypatch):
    async def skip_sleep(_seconds):
        return None

    monkeypatch.setattr(llm_client.asyncio, "sleep", skip_sleep)


def test_call_limit_is_two_http_attempts():
    assert llm_client.MAX_HTTP_ATTEMPTS == 2


def test_missing_api_key_raises_typed_error_without_request(monkeypatch):
    llm_client.GEMINI_API_KEY = ""
    client = SequenceClient([gemini_response()])
    patch_client(monkeypatch, client)

    with pytest.raises(llm_client.NarratorError) as raised:
        asyncio.run(llm_client.call_narrator("private prompt", "turn"))

    assert raised.value.kind == "no_key"
    assert client.calls == []


def test_429_is_not_retried_and_never_returns_fallback_text(monkeypatch):
    client = SequenceClient([FakeResponse(429, {"error": {"message": "quota"}})])
    patch_client(monkeypatch, client)

    with pytest.raises(llm_client.NarratorError) as raised:
        asyncio.run(llm_client.call_narrator("private prompt", "turn"))

    assert raised.value.kind == "rate_limit"
    assert len(client.calls) == 1
    assert "Fallback mode" not in str(raised.value)


@pytest.mark.parametrize("purpose", ["parse", "summary"])
def test_groq_429_is_not_retried(monkeypatch, purpose):
    client = SequenceClient([FakeResponse(429, {"error": {"message": "quota"}})])
    patch_client(monkeypatch, client)

    with pytest.raises(llm_client.NarratorError) as raised:
        asyncio.run(llm_client.call_narrator("prompt", "turn", purpose=purpose))

    assert raised.value.kind == "rate_limit"
    assert len(client.calls) == 1


def test_5xx_retries_once_for_gemini(monkeypatch):
    no_sleep(monkeypatch)
    client = SequenceClient([FakeResponse(503), gemini_response()])
    patch_client(monkeypatch, client)

    result = asyncio.run(llm_client.call_narrator("prompt", "turn"))

    assert result == "Generated narration"
    assert len(client.calls) == 2


def test_timeout_retries_once_for_groq(monkeypatch):
    no_sleep(monkeypatch)
    client = SequenceClient([
        httpx.ReadTimeout("timeout"),
        groq_response('{"action": "wait"}'),
    ])
    patch_client(monkeypatch, client)

    result = asyncio.run(
        llm_client.call_narrator("prompt", "turn", purpose="parse")
    )

    assert result == '{"action": "wait"}'
    assert len(client.calls) == 2


@pytest.mark.parametrize("purpose", ["parse", "summary"])
def test_groq_length_finish_reason_raises_truncated(monkeypatch, purpose):
    records = []
    monkeypatch.setattr(llm_client, "_debug_logger", records.append)
    client = SequenceClient([
        groq_response("partial response", finish_reason="length"),
    ])
    patch_client(monkeypatch, client)

    with pytest.raises(llm_client.NarratorError) as raised:
        asyncio.run(
            llm_client.call_narrator(
                "prompt",
                "input",
                purpose=purpose,
                room_code="TRUNCATED",
            )
        )

    assert raised.value.kind == "truncated"
    assert raised.value.finish_reason == "length"
    assert len(client.calls) == 1
    event = json.loads(records[0])
    assert event["finish_reason"] == "length"
    assert event["error_kind"] == "truncated"


def test_http_client_uses_40_second_timeout(monkeypatch):
    client = SequenceClient([groq_response()])
    received = {}
    monkeypatch.setattr(
        "llm_client.httpx.AsyncClient",
        lambda **kwargs: received.update(kwargs) or client,
    )

    result = asyncio.run(
        llm_client.call_narrator("prompt", "input", purpose="parse")
    )

    assert result == "ok"
    assert received["timeout"] == 40


def test_max_tokens_retries_once_with_increased_output_limit(monkeypatch):
    no_sleep(monkeypatch)
    client = SequenceClient([
        gemini_response("", finish_reason="MAX_TOKENS"),
        gemini_response("Complete narration"),
    ])
    patch_client(monkeypatch, client)

    result = asyncio.run(llm_client.call_narrator("prompt", "turn"))

    limits = [
        kwargs["json"]["generationConfig"]["maxOutputTokens"]
        for _, kwargs in client.calls
    ]
    assert result == "Complete narration"
    assert limits == [8000, 12000]
    assert all(
        kwargs["json"]["generationConfig"]["thinkingConfig"]
        == {"thinkingLevel": "LOW"}
        for _, kwargs in client.calls
    )
    assert all(
        "temperature" not in kwargs["json"]["generationConfig"]
        for _, kwargs in client.calls
    )


def test_second_max_tokens_response_raises_truncated(monkeypatch):
    no_sleep(monkeypatch)
    client = SequenceClient([
        gemini_response("", finish_reason="MAX_TOKENS"),
        gemini_response("", finish_reason="MAX_TOKENS"),
    ])
    patch_client(monkeypatch, client)

    with pytest.raises(llm_client.NarratorError) as raised:
        asyncio.run(llm_client.call_narrator("prompt", "turn"))

    assert raised.value.kind == "truncated"
    assert len(client.calls) == 2


def test_non_stop_finish_reason_is_a_typed_failure(monkeypatch):
    client = SequenceClient([gemini_response("", finish_reason="SAFETY")])
    patch_client(monkeypatch, client)

    with pytest.raises(llm_client.NarratorError) as raised:
        asyncio.run(llm_client.call_narrator("prompt", "turn"))

    assert raised.value.kind == "blocked"
    assert len(client.calls) == 1


def test_gemini_rejects_missing_candidate_text_or_blocked_prompt(monkeypatch):
    no_candidate = FakeResponse(200, {"candidates": []})
    client = SequenceClient([no_candidate])
    patch_client(monkeypatch, client)
    with pytest.raises(llm_client.NarratorError) as raised:
        asyncio.run(llm_client.call_narrator("prompt", "turn"))
    assert raised.value.kind == "empty"

    blocked = FakeResponse(200, {
        "promptFeedback": {"blockReason": "SAFETY"},
        "candidates": [],
    })
    client = SequenceClient([blocked])
    patch_client(monkeypatch, client)
    with pytest.raises(llm_client.NarratorError) as raised:
        asyncio.run(llm_client.call_narrator("prompt", "turn"))
    assert raised.value.kind == "blocked"

    missing_text = FakeResponse(200, {
        "candidates": [{
            "content": {"parts": []},
            "finishReason": "STOP",
        }],
    })
    client = SequenceClient([missing_text])
    patch_client(monkeypatch, client)
    with pytest.raises(llm_client.NarratorError) as raised:
        asyncio.run(llm_client.call_narrator("prompt", "turn"))
    assert raised.value.kind == "empty"


def test_groq_parse_uses_restored_token_limit_and_no_model_failover(monkeypatch):
    client = SequenceClient([
        groq_response(status=404),
        groq_response('{"action": "wait"}'),
    ])
    patch_client(monkeypatch, client)

    with pytest.raises(llm_client.NarratorError) as raised:
        asyncio.run(
            llm_client.call_narrator("prompt", "turn", purpose="parse")
        )

    assert raised.value.kind == "api_error"
    assert len(client.calls) == 1
    request = client.calls[0][1]["json"]
    assert request["model"] == llm_client.GROQ_PARSE_MODEL
    assert request["temperature"] == 0.15
    assert request["max_tokens"] == 700
    assert request["response_format"] == {"type": "json_object"}
    assert request["reasoning_effort"] == "low"


def test_groq_summary_uses_restored_token_limit(monkeypatch):
    client = SequenceClient([groq_response("summary")])
    patch_client(monkeypatch, client)

    result = asyncio.run(
        llm_client.call_narrator("prompt", "summarize", purpose="summary")
    )

    assert result == "summary"
    request = client.calls[0][1]["json"]
    assert request["max_tokens"] == 500
    assert request["temperature"] == 0.15


def test_gemini_request_log_contains_metadata_only(monkeypatch):
    records = []
    monkeypatch.setattr(llm_client, "_debug_logger", records.append)
    client = SequenceClient([gemini_response()])
    patch_client(monkeypatch, client)

    asyncio.run(llm_client.call_narrator(
        "DO_NOT_LOG_PROMPT",
        "DO_NOT_LOG_USER_TEXT",
        room_code="LOGROOM",
    ))

    assert len(records) == 1
    event = json.loads(records[0])
    assert event["room"] == "LOGROOM"
    assert event["purpose"] == "narration"
    assert event["provider"] == "gemini"
    assert event["model"] == llm_client.GEMINI_MODEL
    assert event["http_status"] == 200
    assert event["finishReason"] == "STOP"
    assert event["attempt"] == 1
    assert event["usage"]["thoughtsTokenCount"] == 3
    assert "DO_NOT_LOG" not in records[0]
    assert "fake-gemini-key" not in records[0]


def test_request_count_tracker_counts_each_http_attempt(monkeypatch):
    no_sleep(monkeypatch)
    client = SequenceClient([
        FakeResponse(503),
        gemini_response(),
    ])
    patch_client(monkeypatch, client)

    async def run():
        with llm_client.track_request_counts() as counts:
            await llm_client.call_narrator("prompt", "turn", room_code="R")
            return dict(counts)

    assert asyncio.run(run()) == {"narration": 2}


def test_optional_daily_cap_blocks_without_sending_extra_request(monkeypatch):
    llm_client.GEMINI_DAILY_REQUEST_CAP = 1
    client = SequenceClient([gemini_response()])
    patch_client(monkeypatch, client)

    async def run():
        await llm_client.call_narrator("prompt", "first")
        with pytest.raises(llm_client.NarratorError) as raised:
            await llm_client.call_narrator("prompt", "second")
        return raised.value

    error = asyncio.run(run())
    assert error.kind == "daily_cap"
    assert len(client.calls) == 1


@pytest.mark.parametrize(
    ("purpose", "provider", "semaphore_name", "response"),
    [
        ("narration", "gemini", "_NARRATION_SEMAPHORE", gemini_response()),
        ("parse", "groq", "_PARSE_SEMAPHORE", groq_response("{}")),
    ],
)
def test_provider_concurrency_is_limited(
    monkeypatch,
    purpose,
    provider,
    semaphore_name,
    response,
):
    limit = 2
    monkeypatch.setattr(llm_client, semaphore_name, asyncio.Semaphore(limit))
    active = 0
    peak = 0
    original_sleep = asyncio.sleep

    class ConcurrentClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, *_args, **_kwargs):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await original_sleep(0.01)
            active -= 1
            return response

    monkeypatch.setattr(
        "llm_client.httpx.AsyncClient",
        lambda **_kwargs: ConcurrentClient(),
    )

    async def run_many():
        return await asyncio.gather(*[
            llm_client.call_narrator(
                "prompt",
                "input",
                purpose=purpose,
                room_code="CONCURRENT",
            )
            for _ in range(8)
        ])

    results = asyncio.run(run_many())
    assert len(results) == 8
    assert peak <= limit
    assert peak > 1
