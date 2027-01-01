import asyncio
import contextvars
import json
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Callable, Iterator

import httpx

from env_config import get_backend_setting

GROQ_API_KEY = get_backend_setting("GROQ_API_KEY", "")
GROQ_MODEL = get_backend_setting("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_PARSE_MODEL = get_backend_setting("GROQ_PARSE_MODEL", "openai/gpt-oss-20b")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_API_KEY = get_backend_setting("GEMINI_API_KEY", "")
GEMINI_MODEL = get_backend_setting("GEMINI_MODEL", "gemini-4-hydrogen")
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

MAX_HTTP_ATTEMPTS = 2
RETRY_DELAY_SECONDS = 0.25
HTTP_TIMEOUT_SECONDS = 120
GEMINI_NARRATION_MAX_OUTPUT_TOKENS = 16000
GEMINI_RETRY_MAX_OUTPUT_TOKENS = 16000


def _positive_int_setting(name: str, default: int) -> int:
    value = get_backend_setting(name, str(default))
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if parsed < 1:
        raise ValueError(f"{name} must be a positive integer")
    return parsed


def _optional_positive_int_setting(name: str) -> int | None:
    value = get_backend_setting(name, "").strip()
    if not value:
        return None
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer when set") from exc
    if parsed < 1:
        raise ValueError(f"{name} must be a positive integer when set")
    return parsed


NARRATION_MAX_CONCURRENCY = _positive_int_setting("NARRATION_MAX_CONCURRENCY", 2)
PARSE_MAX_CONCURRENCY = _positive_int_setting("PARSE_MAX_CONCURRENCY", 3)
GEMINI_DAILY_REQUEST_CAP = _optional_positive_int_setting("GEMINI_DAILY_REQUEST_CAP")
_NARRATION_SEMAPHORE = asyncio.Semaphore(NARRATION_MAX_CONCURRENCY)
_PARSE_SEMAPHORE = asyncio.Semaphore(PARSE_MAX_CONCURRENCY)

_CALL_CONFIG = {
    "parse": {"temperature": 0.15, "max_tokens": 700},
    "narration": {
        "max_output_tokens": GEMINI_NARRATION_MAX_OUTPUT_TOKENS,
        "thinking_level": "LOW",
    },
    "summary": {"temperature": 0.15, "max_tokens": 500},
}

_request_counts: contextvars.ContextVar[dict[str, int] | None] = contextvars.ContextVar(
    "llm_request_counts",
    default=None,
)
_prompt_size_estimate: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "llm_prompt_size_estimate",
    default=None,
)
_debug_logger: Callable[[str], None] | None = None
_daily_request_lock = threading.Lock()
_daily_request_date = datetime.now(timezone.utc).date()
_daily_request_count = 0


class NarratorError(Exception):
    def __init__(
        self,
        kind: str,
        purpose: str,
        provider: str,
        model: str,
        *,
        status_code: int | None = None,
        finish_reason: str | None = None,
    ) -> None:
        self.kind = kind
        self.purpose = purpose
        self.provider = provider
        self.model = model
        self.status_code = status_code
        self.finish_reason = finish_reason
        detail = f"{provider} {purpose} call failed ({kind})"
        if status_code is not None:
            detail += f", HTTP {status_code}"
        if finish_reason:
            detail += f", finish reason {finish_reason}"
        super().__init__(detail)


@contextmanager
def track_request_counts() -> Iterator[dict[str, int]]:
    counts: dict[str, int] = {}
    token = _request_counts.set(counts)
    try:
        yield counts
    finally:
        _request_counts.reset(token)


def set_debug_logger(logger: Callable[[str], None]) -> None:
    global _debug_logger
    _debug_logger = logger


def _log_call(
    *,
    room_code: str | None,
    purpose: str,
    provider: str,
    model: str,
    http_status: int | None,
    attempt: int,
    started: float,
    finish_reason: str | None = None,
    usage: dict[str, Any] | None = None,
    error_kind: str | None = None,
    request_sent: bool = True,
) -> None:
    record: dict[str, Any] = {
        "event": "llm_http_call",
        "room": room_code or "unknown",
        "purpose": purpose,
        "provider": provider,
        "model": model,
        "http_status": http_status,
        "attempt": attempt,
        "duration_ms": round((time.perf_counter() - started) * 1000, 3),
        "request_sent": request_sent,
    }
    prompt_size_estimate = _prompt_size_estimate.get()
    if prompt_size_estimate is not None:
        record["prompt_size_estimate_tokens"] = prompt_size_estimate
    if provider == "gemini":
        record["finishReason"] = finish_reason
    else:
        record["finish_reason"] = finish_reason
    if usage:
        record["usage"] = usage
    if error_kind:
        record["error_kind"] = error_kind
    if _debug_logger is not None:
        _debug_logger(json.dumps(record, separators=(",", ":"), ensure_ascii=False))


def _record_request(purpose: str) -> None:
    counts = _request_counts.get()
    if counts is not None:
        counts[purpose] = counts.get(purpose, 0) + 1


def _reserve_gemini_request(
    *,
    purpose: str,
    model: str,
    room_code: str | None,
    attempt: int,
) -> None:
    global _daily_request_count, _daily_request_date
    if GEMINI_DAILY_REQUEST_CAP is None:
        return
    now = datetime.now(timezone.utc)
    with _daily_request_lock:
        if now.date() != _daily_request_date:
            _daily_request_date = now.date()
            _daily_request_count = 0
        if _daily_request_count >= GEMINI_DAILY_REQUEST_CAP:
            started = time.perf_counter()
            _log_call(
                room_code=room_code,
                purpose=purpose,
                provider="gemini",
                model=model,
                http_status=None,
                attempt=attempt,
                started=started,
                error_kind="daily_cap",
                request_sent=False,
            )
            raise NarratorError(
                "daily_cap",
                purpose,
                "Gemini",
                model,
            )
        _daily_request_count += 1


def _usage_for_log(provider: str, data: Any) -> dict[str, Any] | None:
    if not isinstance(data, dict):
        return None
    source_key = "usageMetadata" if provider == "gemini" else "usage"
    usage = data.get(source_key)
    if not isinstance(usage, dict):
        return None
    if provider == "gemini":
        allowed = (
            "promptTokenCount",
            "candidatesTokenCount",
            "totalTokenCount",
            "thoughtsTokenCount",
            "cachedContentTokenCount",
        )
    else:
        allowed = ("prompt_tokens", "completion_tokens", "total_tokens")
    return {key: usage[key] for key in allowed if key in usage}


def _count_http_request(purpose: str) -> None:
    _record_request(purpose)


async def _call_narrator_impl(
    system_prompt: str,
    user_text: str,
    *,
    purpose: str = "narration",
    room_code: str | None = None,
) -> str:
    is_narration = purpose == "narration"
    config = _CALL_CONFIG.get(purpose)
    if config is None:
        raise ValueError(f"Unsupported LLM call purpose: {purpose}")

    provider = "gemini" if is_narration else "groq"
    provider_name = "Gemini" if is_narration else "Groq"
    api_key = GEMINI_API_KEY if is_narration else GROQ_API_KEY
    model_name = (
        GEMINI_MODEL
        if is_narration
        else (GROQ_PARSE_MODEL or GROQ_MODEL)
        if purpose == "parse"
        else GROQ_MODEL
    )
    if not api_key:
        raise NarratorError("no_key", purpose, provider_name, model_name)

    if is_narration:
        request_body: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_text or "begin"}]}],
            "generationConfig": {
                "maxOutputTokens": config["max_output_tokens"],
                "thinkingConfig": {"thinkingLevel": config["thinking_level"]},
            },
        }
        api_url = GEMINI_URL.format(model=model_name)
        headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
        semaphore = _NARRATION_SEMAPHORE
    else:
        request_body = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text or "begin"},
            ],
            **config,
        }
        if "gpt-oss" in model_name:
            request_body["reasoning_effort"] = "low"
        if purpose == "parse":
            request_body["response_format"] = {"type": "json_object"}
        api_url = GROQ_URL
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        semaphore = _PARSE_SEMAPHORE

    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS) as client:
        for attempt in range(1, MAX_HTTP_ATTEMPTS + 1):
            retry_delay = False
            started = time.perf_counter()
            try:
                async with semaphore:
                    if is_narration:
                        _reserve_gemini_request(
                            purpose=purpose,
                            model=model_name,
                            room_code=room_code,
                            attempt=attempt,
                        )
                    _count_http_request(purpose)
                    response = await client.post(
                        api_url,
                        headers=headers,
                        json=request_body,
                    )
            except httpx.TimeoutException as exc:
                _log_call(
                    room_code=room_code,
                    purpose=purpose,
                    provider=provider,
                    model=model_name,
                    http_status=None,
                    attempt=attempt,
                    started=started,
                    error_kind="timeout",
                )
                if attempt < MAX_HTTP_ATTEMPTS:
                    retry_delay = True
                else:
                    raise NarratorError(
                        "timeout", purpose, provider_name, model_name
                    ) from exc
            except httpx.HTTPError as exc:
                _log_call(
                    room_code=room_code,
                    purpose=purpose,
                    provider=provider,
                    model=model_name,
                    http_status=None,
                    attempt=attempt,
                    started=started,
                    error_kind="transport",
                )
                raise NarratorError(
                    "transport", purpose, provider_name, model_name
                ) from exc

            if retry_delay:
                await asyncio.sleep(RETRY_DELAY_SECONDS)
                continue

            status_code = response.status_code
            if status_code == 429:
                _log_call(
                    room_code=room_code,
                    purpose=purpose,
                    provider=provider,
                    model=model_name,
                    http_status=status_code,
                    attempt=attempt,
                    started=started,
                    error_kind="rate_limit",
                )
                raise NarratorError(
                    "rate_limit",
                    purpose,
                    provider_name,
                    model_name,
                    status_code=status_code,
                )
            if status_code >= 500:
                _log_call(
                    room_code=room_code,
                    purpose=purpose,
                    provider=provider,
                    model=model_name,
                    http_status=status_code,
                    attempt=attempt,
                    started=started,
                    error_kind="server",
                )
                if attempt < MAX_HTTP_ATTEMPTS:
                    await asyncio.sleep(RETRY_DELAY_SECONDS)
                    continue
                raise NarratorError(
                    "server",
                    purpose,
                    provider_name,
                    model_name,
                    status_code=status_code,
                )
            if status_code >= 400:
                _log_call(
                    room_code=room_code,
                    purpose=purpose,
                    provider=provider,
                    model=model_name,
                    http_status=status_code,
                    attempt=attempt,
                    started=started,
                    error_kind="api_error",
                )
                raise NarratorError(
                    "api_error",
                    purpose,
                    provider_name,
                    model_name,
                    status_code=status_code,
                )

            try:
                data = response.json()
            except (TypeError, ValueError) as exc:
                _log_call(
                    room_code=room_code,
                    purpose=purpose,
                    provider=provider,
                    model=model_name,
                    http_status=status_code,
                    attempt=attempt,
                    started=started,
                    error_kind="invalid_response",
                )
                raise NarratorError(
                    "invalid_response",
                    purpose,
                    provider_name,
                    model_name,
                    status_code=status_code,
                ) from exc
            if not isinstance(data, dict):
                _log_call(
                    room_code=room_code,
                    purpose=purpose,
                    provider=provider,
                    model=model_name,
                    http_status=status_code,
                    attempt=attempt,
                    started=started,
                    error_kind="invalid_response",
                )
                raise NarratorError(
                    "invalid_response",
                    purpose,
                    provider_name,
                    model_name,
                    status_code=status_code,
                )

            usage = _usage_for_log(provider, data)
            if is_narration:
                prompt_feedback = data.get("promptFeedback", {})
                block_reason = (
                    prompt_feedback.get("blockReason")
                    if isinstance(prompt_feedback, dict)
                    else None
                )
                candidates = data.get("candidates")
                candidate = (
                    candidates[0]
                    if isinstance(candidates, list) and candidates
                    and isinstance(candidates[0], dict)
                    else None
                )
                finish_reason = (
                    candidate.get("finishReason")
                    if isinstance(candidate, dict)
                    else None
                )
                if block_reason:
                    _log_call(
                        room_code=room_code,
                        purpose=purpose,
                        provider=provider,
                        model=model_name,
                        http_status=status_code,
                        attempt=attempt,
                        started=started,
                        finish_reason=str(block_reason),
                        usage=usage,
                        error_kind="blocked",
                    )
                    raise NarratorError(
                        "blocked",
                        purpose,
                        provider_name,
                        model_name,
                        status_code=status_code,
                        finish_reason=str(block_reason),
                    )
                if candidate is None:
                    _log_call(
                        room_code=room_code,
                        purpose=purpose,
                        provider=provider,
                        model=model_name,
                        http_status=status_code,
                        attempt=attempt,
                        started=started,
                        usage=usage,
                        error_kind="empty",
                    )
                    raise NarratorError(
                        "empty",
                        purpose,
                        provider_name,
                        model_name,
                        status_code=status_code,
                    )
                if finish_reason != "STOP":
                    error_kind = (
                        "truncated"
                        if finish_reason == "MAX_TOKENS"
                        else "blocked"
                        if finish_reason in {
                            "SAFETY", "RECITATION", "BLOCKLIST",
                            "PROHIBITED_CONTENT", "SPII",
                        }
                        else "finish_reason"
                    )
                    _log_call(
                        room_code=room_code,
                        purpose=purpose,
                        provider=provider,
                        model=model_name,
                        http_status=status_code,
                        attempt=attempt,
                        started=started,
                        finish_reason=finish_reason,
                        usage=usage,
                        error_kind=error_kind,
                    )
                    if finish_reason == "MAX_TOKENS" and attempt < MAX_HTTP_ATTEMPTS:
                        current_limit = request_body["generationConfig"]["maxOutputTokens"]
                        request_body["generationConfig"]["maxOutputTokens"] = min(
                            max(current_limit + 1, int(current_limit * 1.5)),
                            GEMINI_RETRY_MAX_OUTPUT_TOKENS,
                        )
                        await asyncio.sleep(RETRY_DELAY_SECONDS)
                        continue
                    raise NarratorError(
                        error_kind,
                        purpose,
                        provider_name,
                        model_name,
                        status_code=status_code,
                        finish_reason=finish_reason,
                    )
                content = candidate.get("content")
                parts = content.get("parts") if isinstance(content, dict) else None
                text = (
                    "".join(
                        part["text"]
                        for part in parts
                        if isinstance(part, dict) and isinstance(part.get("text"), str)
                    )
                    if isinstance(parts, list)
                    else ""
                )
                if not text.strip():
                    _log_call(
                        room_code=room_code,
                        purpose=purpose,
                        provider=provider,
                        model=model_name,
                        http_status=status_code,
                        attempt=attempt,
                        started=started,
                        finish_reason=finish_reason,
                        usage=usage,
                        error_kind="empty",
                    )
                    raise NarratorError(
                        "empty",
                        purpose,
                        provider_name,
                        model_name,
                        status_code=status_code,
                        finish_reason=finish_reason,
                    )
                _log_call(
                    room_code=room_code,
                    purpose=purpose,
                    provider=provider,
                    model=model_name,
                    http_status=status_code,
                    attempt=attempt,
                    started=started,
                    finish_reason=finish_reason,
                    usage=usage,
                )
                return text

            choices = data.get("choices")
            choice = (
                choices[0]
                if isinstance(choices, list) and choices
                and isinstance(choices[0], dict)
                else None
            )
            finish_reason = choice.get("finish_reason") if choice else None
            if finish_reason != "stop":
                error_kind = (
                    "truncated"
                    if finish_reason == "length"
                    else "finish_reason"
                )
                _log_call(
                    room_code=room_code,
                    purpose=purpose,
                    provider=provider,
                    model=model_name,
                    http_status=status_code,
                    attempt=attempt,
                    started=started,
                    finish_reason=finish_reason,
                    usage=usage,
                    error_kind=error_kind,
                )
                raise NarratorError(
                    error_kind,
                    purpose,
                    provider_name,
                    model_name,
                    status_code=status_code,
                    finish_reason=finish_reason,
                )
            message = choice.get("message") if choice else None
            text = message.get("content") if isinstance(message, dict) else None
            if not isinstance(text, str) or not text.strip():
                _log_call(
                    room_code=room_code,
                    purpose=purpose,
                    provider=provider,
                    model=model_name,
                    http_status=status_code,
                    attempt=attempt,
                    started=started,
                    finish_reason=finish_reason,
                    usage=usage,
                    error_kind="empty",
                )
                raise NarratorError(
                    "empty",
                    purpose,
                    provider_name,
                    model_name,
                    status_code=status_code,
                    finish_reason=finish_reason,
                )
            _log_call(
                room_code=room_code,
                purpose=purpose,
                provider=provider,
                model=model_name,
                http_status=status_code,
                attempt=attempt,
                started=started,
                finish_reason=finish_reason,
                usage=usage,
            )
            return text

    raise AssertionError("HTTP attempt loop exited unexpectedly")


async def call_narrator(
    system_prompt: str,
    user_text: str,
    *,
    purpose: str = "narration",
    room_code: str | None = None,
) -> str:
    prompt_characters = len(system_prompt) + len(user_text or "begin")
    token = _prompt_size_estimate.set(max(1, (prompt_characters + 3) // 4))
    try:
        return await _call_narrator_impl(
            system_prompt,
            user_text,
            purpose=purpose,
            room_code=room_code,
        )
    finally:
        _prompt_size_estimate.reset(token)
