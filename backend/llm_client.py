import asyncio
import os
import httpx

from env_config import get_backend_setting

GROQ_API_KEY = get_backend_setting("GROQ_API_KEY", "")
GROQ_MODEL = get_backend_setting("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_PARSE_MODEL = get_backend_setting("GROQ_PARSE_MODEL", "openai/gpt-oss-20b")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_API_KEY = get_backend_setting("GEMINI_API_KEY", "")
GEMINI_MODEL = get_backend_setting("GEMINI_MODEL", "gemini-4-hydrogen")
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

_CALL_CONFIG = {
    "parse": {"temperature": 0.15, "max_tokens": 1000},
    "narration": {"temperature": 0.8, "max_tokens": 3000},
    "summary": {"temperature": 0.15, "max_tokens": 1000},
}


async def call_narrator(system_prompt: str, user_text: str, *, purpose: str = "narration") -> str:
    is_narration = purpose == "narration"
    api_key = GEMINI_API_KEY if is_narration else GROQ_API_KEY
    provider = "Google AI Studio" if is_narration else "Groq"
    if not api_key:
        return (
            f"Fallback mode: no {provider} API key was configured on the server. "
            "Proceeding with a deterministic fallback narrator. "
            "Next decision: perform the user's requested action using local logic."
        )

    config = _CALL_CONFIG.get(purpose)
    if config is None:
        raise ValueError(f"Unsupported Groq call purpose: {purpose}")

    model_candidates = [GEMINI_MODEL] if is_narration else [GROQ_MODEL]
    if purpose == "parse":
        model_candidates = [candidate for candidate in [GROQ_PARSE_MODEL, GROQ_MODEL] if candidate]
        model_candidates = list(dict.fromkeys(model_candidates))

    last_body = None
    last_error = None

    for model_name in model_candidates:
        if is_narration:
            request_body = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_text or "begin"}]}],
                "generationConfig": {
                    "temperature": config["temperature"],
                    "maxOutputTokens": config["max_tokens"],
                },
            }
            api_url = GEMINI_URL.format(model=model_name)
            headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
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

        response = None
        async with httpx.AsyncClient(timeout=60) as client:
            for attempt in range(2):
                try:
                    response = await client.post(
                        api_url,
                        headers=headers,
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
            if is_narration:
                parts = data["candidates"][0]["content"]["parts"]
                text = "".join(part["text"] for part in parts if "text" in part)
                if not text:
                    raise ValueError("Google AI Studio response contained no text")
                return text
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            err = RuntimeError(f"{provider} response did not contain expected text. Raw response:\n{response.text}")
            err.raw_response = response.text
            raise err from exc
        except ValueError as exc:
            err = RuntimeError(f"{provider} response did not contain expected text. Raw response:\n{response.text}")
            err.raw_response = response.text
            raise err from exc

    if last_body is not None:
        err = RuntimeError(f"{provider} request failed for every model candidate. Raw response:\n{last_body}")
        err.raw_response = last_body
        raise err
    raise RuntimeError(f"{provider} request failed without a response.") from last_error