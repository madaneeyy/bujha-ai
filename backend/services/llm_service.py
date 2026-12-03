import os
import re
import threading
import time
from typing import Any, Dict, List, Optional

import requests


LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b-instruct")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
OLLAMA_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0.2"))
OLLAMA_NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "1000"))
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "5m")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_BASE_URL = "https://api.groq.com/openai/v1/chat/completions"

# Answer length limit for Groq. Reasoning models (openai/gpt-oss-*) spend
# part of this budget on hidden reasoning, so 1000 tokens truncated answers.
GROQ_MAX_TOKENS = int(os.getenv("GROQ_MAX_TOKENS", "4096"))

# gpt-oss models accept reasoning_effort (low/medium/high). "low" leaves
# most of the token budget for the visible answer. Set to "" to omit.
GROQ_REASONING_EFFORT = os.getenv("GROQ_REASONING_EFFORT", "low").strip().lower()

TRUNCATION_NOTICE = (
    "\n\n*The answer was cut off because it reached the length limit. "
    "Ask a narrower follow-up question for the rest.*"
)


_ollama_client = None


def _get_ollama_client():
    """Create the Ollama client only when the Ollama provider is used, so a
    Groq deployment never imports the ollama package."""
    global _ollama_client
    if _ollama_client is None:
        import ollama

        _ollama_client = ollama.Client(host=OLLAMA_HOST)
    return _ollama_client


def get_provider() -> str:
    return LLM_PROVIDER


def get_model() -> str:
    if LLM_PROVIDER == "groq":
        return GROQ_MODEL

    return OLLAMA_MODEL


def _groq_headers() -> Dict[str, str]:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not configured.")

    return {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }


def chat(
    *,
    messages: List[Dict[str, str]],
    stream: bool = False,
    timeout: Optional[float] = None,
) -> Any:
    """
    Generate a response using the configured LLM provider.

    Supported providers:
    - ollama
    - groq
    """

    if LLM_PROVIDER == "ollama":
        return _get_ollama_client().chat(
            model=OLLAMA_MODEL,
            messages=messages,
            options={
                "num_ctx": OLLAMA_NUM_CTX,
                "temperature": OLLAMA_TEMPERATURE,
                "num_predict": OLLAMA_NUM_PREDICT,
            },
            keep_alive=OLLAMA_KEEP_ALIVE,
            stream=stream,
        )

    if LLM_PROVIDER == "groq":
        payload = {
            "model": GROQ_MODEL,
            "messages": messages,
            "temperature": OLLAMA_TEMPERATURE,
            "max_tokens": GROQ_MAX_TOKENS,
            "stream": stream,
        }

        if GROQ_REASONING_EFFORT and GROQ_MODEL.startswith("openai/gpt-oss"):
            payload["reasoning_effort"] = GROQ_REASONING_EFFORT

        response = requests.post(
            GROQ_BASE_URL,
            headers=_groq_headers(),
            json=payload,
            timeout=(min(15, timeout), timeout) if timeout else (15, 120),
            stream=stream,
        )

        # Groq reports the remaining allowance on every response, including
        # 429s; keep the latest values for GET /llm/usage.
        record_rate_limits(response.headers)

        response.raise_for_status()

        if stream:
            # Return complete SSE lines rather than arbitrary network byte
            # chunks. This makes extract_stream_content() reliable when
            # FastAPI forwards Groq's streamed response to the frontend.
            return response.iter_lines(decode_unicode=False)

        return response.json()

    raise RuntimeError(
        f"Unsupported LLM_PROVIDER: {LLM_PROVIDER}. "
        "Use 'ollama' or 'groq'."
    )


def check_connection() -> Dict[str, Any]:
    """
    Check whether the configured provider is reachable.
    """

    if LLM_PROVIDER == "ollama":
        try:
            result = _get_ollama_client().list()

            models = []

            try:
                model_items = getattr(result, "models", []) or []

                for model in model_items:
                    model_name = getattr(model, "model", None)

                    if model_name:
                        models.append(str(model_name))

            except Exception:
                pass

            return {
                "provider": "ollama",
                "connected": True,
                "model": OLLAMA_MODEL,
                "model_available": OLLAMA_MODEL in models,
                "models": models,
                "host": OLLAMA_HOST,
            }

        except Exception as exc:
            return {
                "provider": "ollama",
                "connected": False,
                "model": OLLAMA_MODEL,
                "model_available": False,
                "host": OLLAMA_HOST,
                "error": str(exc),
            }

    if LLM_PROVIDER == "groq":
        if not GROQ_API_KEY:
            return {
                "provider": "groq",
                "connected": False,
                "model": GROQ_MODEL,
                "model_available": False,
                "error": "GROQ_API_KEY is not configured.",
            }

        try:
            response = requests.get(
                "https://api.groq.com/openai/v1/models",
                headers=_groq_headers(),
                timeout=(10, 15),
            )

            response.raise_for_status()

            data = response.json()
            models = [
                str(model.get("id"))
                for model in data.get("data", [])
                if model.get("id")
            ]

            return {
                "provider": "groq",
                "connected": True,
                "model": GROQ_MODEL,
                "model_available": GROQ_MODEL in models,
                "models": models,
            }

        except Exception as exc:
            return {
                "provider": "groq",
                "connected": False,
                "model": GROQ_MODEL,
                "model_available": False,
                "error": str(exc),
            }

    return {
        "provider": LLM_PROVIDER,
        "connected": False,
        "model": get_model(),
        "model_available": False,
        "error": f"Unsupported LLM_PROVIDER: {LLM_PROVIDER}",
    }


# ------------------------------------------------------------------
# Groq rate limits (from response headers; no extra API calls)
# ------------------------------------------------------------------

_rate_limits: Dict[str, Any] = {}
_rate_lock = threading.Lock()
_DURATION_RE = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")


def _parse_duration(value: Optional[str]) -> Optional[float]:
    """Groq reset times look like "6h15m50.4s", "2m59.56s" or "547ms"."""
    if not value:
        return None
    units = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}
    parts = _DURATION_RE.findall(value.strip())
    if not parts:
        return None
    return sum(float(number) * units[unit] for number, unit in parts)


def _int_header(headers: Any, name: str) -> Optional[int]:
    try:
        return int(str(headers.get(name)).strip())
    except (TypeError, ValueError):
        return None


def record_rate_limits(headers: Any) -> None:
    """Store Groq's x-ratelimit-* headers. Requests are per day (rolling),
    tokens per minute. Groq does not report the daily token allowance."""
    if not headers or headers.get("x-ratelimit-limit-requests") is None:
        return
    now = time.time()
    request_reset = _parse_duration(headers.get("x-ratelimit-reset-requests"))
    token_reset = _parse_duration(headers.get("x-ratelimit-reset-tokens"))
    snapshot = {
        "model": GROQ_MODEL,
        "observed_at": now,
        "requests_per_day": _int_header(headers, "x-ratelimit-limit-requests"),
        "requests_remaining": _int_header(headers, "x-ratelimit-remaining-requests"),
        "requests_reset_at": now + request_reset if request_reset is not None else None,
        "tokens_per_minute": _int_header(headers, "x-ratelimit-limit-tokens"),
        "tokens_remaining": _int_header(headers, "x-ratelimit-remaining-tokens"),
        "tokens_reset_at": now + token_reset if token_reset is not None else None,
    }
    with _rate_lock:
        _rate_limits.clear()
        _rate_limits.update(snapshot)


def get_rate_limits() -> Optional[Dict[str, Any]]:
    """Latest Groq allowance, or None before the first Groq call since the
    process started (e.g. right after the free Render instance wakes)."""
    with _rate_lock:
        return dict(_rate_limits) if _rate_limits else None


def extract_content(response: Any) -> str:
    """
    Extract assistant text from either Ollama or Groq responses.
    """

    if LLM_PROVIDER == "ollama":
        content = getattr(
            getattr(response, "message", None),
            "content",
            None,
        )

        return str(content or "").strip()

    if LLM_PROVIDER == "groq":
        try:
            return str(
                response["choices"][0]["message"]["content"] or ""
            ).strip()
        except (KeyError, IndexError, TypeError):
            return ""

    return ""


def extract_stream_content(chunk: Any) -> Optional[str]:
    """
    Extract a streamed text chunk from either provider.

    Ollama:
        chunk.message.content

    Groq:
        OpenAI-compatible SSE:
        data: {"choices":[{"delta":{"content":"..."}}]}
    """

    if LLM_PROVIDER == "ollama":
        content = getattr(
            getattr(chunk, "message", None),
            "content",
            None,
        )

        if content:
            return str(content)

        return None

    if LLM_PROVIDER == "groq":
        try:
            import json

            line = chunk.decode("utf-8") if isinstance(chunk, bytes) else str(chunk)
            line = line.strip()

            if not line or not line.startswith("data:"):
                return None

            data = line[5:].strip()

            if data == "[DONE]":
                return None

            parsed = json.loads(data)
            choices = parsed.get("choices") or []

            if not choices:
                return None

            delta = choices[0].get("delta") or {}
            content = delta.get("content")

            if content:
                return str(content)

        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, IndexError):
            return None

        return None

    return None

def extract_finish_reason(response_or_chunk: Any) -> Optional[str]:
    """
    Return why generation stopped ("stop", "length", ...) when the
    response/stream chunk says so, otherwise None.

    "length" means the answer was truncated by the token limit.
    """

    if LLM_PROVIDER == "ollama":
        reason = getattr(response_or_chunk, "done_reason", None)
        return str(reason) if reason else None

    if LLM_PROVIDER == "groq":
        try:
            import json

            data = response_or_chunk
            if isinstance(data, (bytes, str)):
                line = data.decode("utf-8") if isinstance(data, bytes) else data
                line = line.strip()
                if not line.startswith("data:"):
                    return None
                payload = line[5:].strip()
                if payload == "[DONE]":
                    return None
                data = json.loads(payload)

            choices = (data or {}).get("choices") or []
            if choices:
                reason = choices[0].get("finish_reason")
                return str(reason) if reason else None
        except (UnicodeDecodeError, ValueError, AttributeError, TypeError):
            return None

    return None
