import asyncio
import os
import httpx

from env_config import get_backend_setting

GROQ_API_KEY = get_backend_setting("GROQ_API_KEY", "")
GROQ_MODEL = get_backend_setting("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_PARSE_MODEL = get_backend_setting("GROQ_PARSE_MODEL", "openai/gpt-oss-20b")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
OPENROUTER_API_KEY = get_backend_setting("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = get_backend_setting("OPENROUTER_MODEL", "google/gemma-4-31b-it:free")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

_CALL_CONFIG = {
    "parse": {"temperature": 0.15, "max_tokens": 700},
    "narration": {"temperature": 0.8, "max_tokens": 900},
    "summary": {"temperature": 0.15, "max_tokens": 500},
}


async def call_narrator(system_prompt: str, user_text: str, *, purpose: str = "narration") -> str:
    is_narration = purpose == "narration"
    api_key = OPENROUTER_API_KEY if is_narration else GROQ_API_KEY
    api_url = OPENROUTER_URL if is_narration else GROQ_URL
    provider = "OpenRouter" if is_narration else "Groq"
    if not api_key:
        return (
            f"Fallback mode: no {provider} API key was configured on the server. "
            "Proceeding with a deterministic fallback narrator. "
            "Next decision: perform the user's requested action using local logic."
        )

    config = _CALL_CONFIG.get(purpose)
    if config is None:
        raise ValueError(f"Unsupported Groq call purpose: {purpose}")

    model_candidates = [OPENROUTER_MODEL] if is_narration else [GROQ_MODEL]
    if purpose == "parse":
        model_candidates = [candidate for candidate in [GROQ_PARSE_MODEL, GROQ_MODEL] if candidate]
        model_candidates = list(dict.fromkeys(model_candidates))

    last_body = None
    last_error = None

    for model_name in model_candidates:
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

        response = None
        async with httpx.AsyncClient(timeout=60) as client:
            for attempt in range(2):
                try:
                    response = await client.post(
                        api_url,
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": f"Bearer {api_key}",
                        },
                        json=request_body,
                    )
                except httpx.TimeoutException as exc:
                    last_error = exc
                    if attempt == 0:
                        await asyncio.sleep(0.25)
                        continue
                    raise RuntimeError(f"{provider} request timed out after retry.") from exc

                if response.status_code == 429 or response.status_code >= 500:
                    if attempt == 0:
                        await asyncio.sleep(0.25)
                        continue
                break

        if response is None:
            raise RuntimeError(f"{provider} request failed without a response.") from last_error

        if response.status_code >= 400:
            body = response.text or "<empty response>"
            last_body = body
            if response.status_code in (401, 403):
                err = RuntimeError(f"{provider} API key was rejected ({response.status_code}). Raw response:\n{body}")
                err.raw_response = body
                raise err
            if response.status_code == 429:
                return (
                    "Fallback mode: the narrator LLM quota was exceeded. "
                    "Proceeding with a deterministic fallback narrator. "
                    "Next decision: perform the user's requested action using local logic."
                )
            if response.status_code == 404 and model_name != model_candidates[-1]:
                continue
            err = RuntimeError(f"{provider} request failed ({response.status_code}). Raw response:\n{body}")
            err.raw_response = body
            raise err

        try:
            data = response.json()
        except ValueError as exc:
            err = RuntimeError(f"{provider} returned a non-JSON payload. Raw response:\n{response.text}")
            err.raw_response = response.text
            raise err from exc

        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            err = RuntimeError(f"{provider} response did not contain expected text. Raw response:\n{response.text}")
            err.raw_response = response.text
            raise err from exc

    if last_body is not None:
        err = RuntimeError(f"{provider} request failed for every model candidate. Raw response:\n{last_body}")
        err.raw_response = last_body
        raise err
    raise RuntimeError(f"{provider} request failed without a response.") from last_error