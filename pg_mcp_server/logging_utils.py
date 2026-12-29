"""Self-contained secret-redacting structured JSON logging for pg_mcp_server.

Kept inside pg_mcp_server so the standalone Render service never imports api/__init__.py
(which pulls in FastAPI, Neo4j, Groq, LangChain, and LangGraph).
"""

from __future__ import annotations

import contextvars
import json
import logging
import re
import uuid
from typing import Any

_REQUEST_ID_VAR: contextvars.ContextVar[str] = contextvars.ContextVar("pg_mcp_request_id", default="-")
_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_SENSITIVE_KEY_FRAGMENTS = (
    "password",
    "secret",
    "api_key",
    "apikey",
    "token",
    "cookie",
    "authorization",
    "dsn",
    "email",
    "phone",
    "credential",
)


def normalize_request_id(candidate: str | None) -> str:
    cleaned = (candidate or "").strip()
    if cleaned and _SAFE_REQUEST_ID_RE.match(cleaned):
        return cleaned
    return uuid.uuid4().hex


def set_request_id(request_id: str) -> contextvars.Token[str]:
    return _REQUEST_ID_VAR.set(request_id)


def reset_request_id(token: contextvars.Token[str]) -> None:
    _REQUEST_ID_VAR.reset(token)


def sanitize_log_fields(fields: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in fields.items():
        lowered = key.lower()
        if any(frag in lowered for frag in _SENSITIVE_KEY_FRAGMENTS):
            cleaned[key] = "[REDACTED]"
            continue
        if isinstance(value, str) and len(value) > 200:
            cleaned[key] = value[:200] + "..."
        else:
            cleaned[key] = value
    return cleaned


def log_event(logger: logging.Logger, level: int, event: str, **fields: Any) -> None:
    payload: dict[str, Any] = {
        "event": event,
        "request_id": _REQUEST_ID_VAR.get(),
        **sanitize_log_fields(fields),
    }
    logger.log(level, "%s", json.dumps(payload, default=str, ensure_ascii=False))

