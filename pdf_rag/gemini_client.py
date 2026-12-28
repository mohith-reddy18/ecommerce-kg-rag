"""Gemini Vision/summary/planner client ported verbatim from Intelligent-RAG."""

from __future__ import annotations

import os
import threading
from typing import Any

PRIMARY_MODEL = "gemini-3.8-flash"
FALLBACK_MODEL = "gemini-3.5-flash-lite"

_CLIENT_LOCK = threading.Lock()
_CACHED_CLIENTS: dict[str, Any] = {}


def _resolve_api_key(api_key: str | None = None) -> str | None:
    cleaned = (api_key if api_key is not None else os.environ.get("GEMINI_API_KEY") or "").strip()
    return cleaned or None


def get_gemini_client(api_key: str | None = None) -> Any | None:
    """Return a cached google-genai Client configured identically to Intelligent-RAG (or None if unset)."""
    key = _resolve_api_key(api_key)
    if not key:
        return None
    with _CLIENT_LOCK:
        cached = _CACHED_CLIENTS.get(key)
        if cached is not None:
            return cached
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(
                timeout=30_000,
                retry_options=types.HttpRetryOptions(attempts=4),
            ),
        )
        _CACHED_CLIENTS[key] = client
        return client


def generate_content_with_fallback(
    contents: Any,
    *,
    models: tuple[str, ...] = (PRIMARY_MODEL, FALLBACK_MODEL),
    config: Any | None = None,
    api_key: str | None = None,
) -> str:
    """Call Gemini generate_content with Intelligent-RAG's exact timeout, retry attempts=4, and fallback."""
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
        except Exception as error:
            last_error = error

        if index == len(models) - 1:
            break

    assert last_error is not None
    raise last_error

