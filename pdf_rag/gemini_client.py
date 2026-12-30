"""Gemini Vision/summary/planner client ported from Intelligent-RAG with Render-safe timeouts and fallback."""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

logger = logging.getLogger(__name__)

PRIMARY_MODEL = "gemini-3.8-flash"
FALLBACK_MODEL = "gemini-3.5-flash-lite"

_CLIENT_LOCK = threading.Lock()
_CACHED_CLIENTS: dict[tuple[str, int, int], Any] = {}


def _resolve_api_key(api_key: str | None = None) -> str | None:
    cleaned = (api_key if api_key is not None else os.environ.get("GEMINI_API_KEY") or "").strip()
    return cleaned or None


def _resolve_timeout_and_attempts() -> tuple[int, int]:
    is_render = (os.environ.get("RENDER") or "").strip().lower() == "true"
    default_timeout = 15_000 if is_render else 30_000
    default_attempts = 2 if is_render else 4
    try:
        timeout_ms = max(1_000, int(os.environ.get("GEMINI_TIMEOUT_MS", str(default_timeout))))
    except ValueError:
        timeout_ms = default_timeout
    try:
        attempts = max(1, min(6, int(os.environ.get("GEMINI_RETRY_ATTEMPTS", str(default_attempts)))))
    except ValueError:
        attempts = default_attempts
    return timeout_ms, attempts


def get_gemini_client(api_key: str | None = None) -> Any | None:
    """Return a cached google-genai Client with bounded timeout/retries (or None if unset)."""
    key = _resolve_api_key(api_key)
    if not key:
        return None
    timeout_ms, attempts = _resolve_timeout_and_attempts()
    cache_key = (key, timeout_ms, attempts)
    with _CLIENT_LOCK:
        cached = _CACHED_CLIENTS.get(cache_key)
        if cached is not None:
            return cached
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(
                timeout=timeout_ms,
                retry_options=types.HttpRetryOptions(
                    attempts=attempts,
                    initial_delay=0.5,
                    max_delay=4.0,
                    exp_base=2.0,
                    jitter=0.25,
                ),
            ),
        )
        _CACHED_CLIENTS[cache_key] = client
        return client


def generate_content_with_fallback(
    contents: Any,
    *,
    models: tuple[str, ...] = (PRIMARY_MODEL, FALLBACK_MODEL),
    config: Any | None = None,
    api_key: str | None = None,
) -> str:
    """Call Gemini generate_content with bounded retries and immediate fallback on transient 503/504 errors."""
    client = get_gemini_client(api_key)
    if client is None:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    from google.genai import errors

    last_error: Exception | None = None
    for index, model in enumerate(models):
        try:
            kwargs: dict[str, Any] = {"model": model, "contents": contents}
            if config is not None:
                kwargs["config"] = config
            response = client.models.generate_content(**kwargs)
            return (response.text or "").strip()
        except errors.APIError as error:
            # Fail fast on client/auth errors that won't succeed on a fallback model.
            if error.code in (400, 401, 403):
                raise
            last_error = error
            if index < len(models) - 1:
                logger.warning(
                    "Gemini model '%s' failed with status %s; falling back to '%s'.",
                    model,
                    getattr(error, "code", type(error).__name__),
                    models[index + 1],
                )
        except Exception as error:
            last_error = error
            if index < len(models) - 1:
                logger.warning(
                    "Gemini model '%s' failed (%s); falling back to '%s'.",
                    model,
                    type(error).__name__,
                    models[index + 1],
                )

        if index == len(models) - 1:
            break

    assert last_error is not None
    raise last_error

