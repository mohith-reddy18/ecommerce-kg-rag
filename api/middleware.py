"""Zero-dependency pure ASGI middleware: streaming body-size guard, rate limit, headers, request ID."""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from api.observability import normalize_request_id, reset_request_id, set_request_id

DEFAULT_MAX_REQUEST_BODY_BYTES = 64 * 1024  # 64 KB
DEFAULT_MAX_PDF_UPLOAD_REQUEST_BYTES = 50 * 1024 * 1024  # 50 MB multipart PDF upload
_PDF_UPLOAD_PATHS = frozenset({"/api/pdfs/upload", "/api/pdfs/upload/stream"})
_MUTATING_METHODS = {"POST", "PUT", "PATCH"}


class SlidingWindowRateLimiter:
    """Thread-safe bounded in-memory sliding-window rate limiter keyed by route + client IP."""

    def __init__(self, *, max_keys: int = 2048) -> None:
        self._max_keys = max(64, int(max_keys))
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def allow(self, key: str, *, limit: int, window_seconds: float) -> tuple[bool, float]:
        """Return (allowed, retry_after_seconds)."""
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            if len(self._buckets) >= self._max_keys and key not in self._buckets:
                oldest_key = min(
                    self._buckets,
                    key=lambda k: self._buckets[k][-1] if self._buckets[k] else 0.0,
                )
                self._buckets.pop(oldest_key, None)

            q = self._buckets.setdefault(key, deque())
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                retry_after = max(1.0, window_seconds - (now - q[0]))
                return False, retry_after
            q.append(now)
            return True, 0.0


def _headers_dict(scope: Scope) -> dict[str, str]:
    result: dict[str, str] = {}
    for k, v in scope.get("headers") or []:
        result[k.decode("latin-1").lower()] = v.decode("latin-1")
    return result


def _client_key(scope: Scope) -> str:
    # Always key by peer IP so dropping/rotating cookies cannot bypass rate limiting.
    client = scope.get("client")
    client_host = client[0] if client and len(client) > 0 else "unknown"
    return f"ip:{client_host}"


def _security_headers(request_id: str) -> list[tuple[bytes, bytes]]:
    return [
        (b"x-request-id", request_id.encode("latin-1")),
        (b"x-content-type-options", b"nosniff"),
        (b"x-frame-options", b"DENY"),
        (b"referrer-policy", b"strict-origin-when-cross-origin"),
        (b"cache-control", b"no-store"),
    ]


async def _send_json_error(
    send: Send,
    *,
    status_code: int,
    detail: str,
    request_id: str,
    extra_headers: list[tuple[bytes, bytes]] | None = None,
) -> None:
    body = json.dumps({"detail": detail}).encode("utf-8")
    headers: list[tuple[bytes, bytes]] = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("latin-1")),
        *_security_headers(request_id),
    ]
    if extra_headers:
        headers.extend(extra_headers)
    await send({"type": "http.response.start", "status": status_code, "headers": headers})
    await send({"type": "http.response.body", "body": body, "more_body": False})


class ProductionSecurityMiddleware:
    """Pure ASGI middleware enforcing streaming body-size limits, rate limits, headers, and request IDs."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        allowed_origin_set: set[str] | None = None,
        rate_limiter: SlidingWindowRateLimiter | None = None,
        max_body_bytes: int | None = None,
        chat_limit_per_min: int | None = None,
        retrieve_limit_per_min: int | None = None,
    ) -> None:
        self.app = app
        self._allowed_origins = allowed_origin_set or set()
        self._limiter = rate_limiter or SlidingWindowRateLimiter()
        self._max_body_bytes = (
            int(max_body_bytes)
            if max_body_bytes is not None
            else max(1, int(os.environ.get("MAX_REQUEST_BODY_BYTES", str(DEFAULT_MAX_REQUEST_BODY_BYTES))))
        )
        self._max_pdf_body_bytes = max(
            self._max_body_bytes,
            int(os.environ.get("MAX_PDF_REQUEST_BYTES", str(DEFAULT_MAX_PDF_UPLOAD_REQUEST_BYTES))),
        )
        self._chat_limit = (
            int(chat_limit_per_min)
            if chat_limit_per_min is not None
            else max(1, int(os.environ.get("RATE_LIMIT_CHAT_PER_MINUTE", "20")))
        )
        self._retrieve_limit = (
            int(retrieve_limit_per_min)
            if retrieve_limit_per_min is not None
            else max(1, int(os.environ.get("RATE_LIMIT_RETRIEVE_PER_MINUTE", "40")))
        )

    def _cors_headers(self, headers_map: dict[str, str]) -> list[tuple[bytes, bytes]]:
        raw_origin = (headers_map.get("origin") or "").strip()
        if raw_origin and raw_origin.rstrip("/").lower() in self._allowed_origins:
            return [
                (b"access-control-allow-origin", raw_origin.encode("latin-1")),
                (b"access-control-allow-credentials", b"true"),
                (b"vary", b"Origin"),
            ]
        return []

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        headers_map = _headers_dict(scope)
        req_id = normalize_request_id(headers_map.get("x-request-id"))
        token = set_request_id(req_id)

        try:
            method = str(scope.get("method") or "GET").upper()
            path = str(scope.get("path") or "/")
            cors_hdrs = self._cors_headers(headers_map)
            active_max_bytes = (
                self._max_pdf_body_bytes
                if (method == "POST" and path in _PDF_UPLOAD_PATHS)
                else self._max_body_bytes
            )

            # 1. Fast-reject clearly invalid/oversized Content-Length before consuming rate-limit quota.
            if method in _MUTATING_METHODS:
                raw_cl = headers_map.get("content-length")
                if raw_cl is not None:
                    try:
                        declared_len = int(raw_cl.strip())
                    except ValueError:
                        await _send_json_error(
                            send,
                            status_code=400,
                            detail="Invalid Content-Length header.",
                            request_id=req_id,
                            extra_headers=cors_hdrs,
                        )
                        return
                    if declared_len < 0:
                        await _send_json_error(
                            send,
                            status_code=400,
                            detail="Invalid Content-Length header.",
                            request_id=req_id,
                            extra_headers=cors_hdrs,
                        )
                        return
                    if declared_len > active_max_bytes:
                        await _send_json_error(
                            send,
                            status_code=413,
                            detail="Request payload exceeds maximum allowed size.",
                            request_id=req_id,
                            extra_headers=cors_hdrs,
                        )
                        return

            # 2. Sliding-window rate limiting on expensive endpoints.
            limit_cfg: tuple[str, int] | None = None
            if method == "POST" and path in ("/api/chat", "/api/chat/stream"):
                limit_cfg = ("chat", self._chat_limit)
            elif method == "POST" and path in ("/api/retrieve", "/api/pdfs/search"):
                limit_cfg = ("retrieve", self._retrieve_limit)

            if limit_cfg is not None:
                bucket_name, max_per_min = limit_cfg
                allowed, retry_after = self._limiter.allow(
                    f"{bucket_name}:{_client_key(scope)}",
                    limit=max_per_min,
                    window_seconds=60.0,
                )
                if not allowed:
                    extra = [*cors_hdrs, (b"retry-after", str(int(round(retry_after))).encode("latin-1"))]
                    await _send_json_error(
                        send,
                        status_code=429,
                        detail="Rate limit exceeded. Please retry shortly.",
                        request_id=req_id,
                        extra_headers=extra,
                    )
                    return

            # 3. Enforce MAX_REQUEST_BODY_BYTES strictly on actual streamed bytes (handles chunked & spoofed Content-Length).
            replay_receive = receive
            if method in _MUTATING_METHODS:
                chunks: list[bytes] = []
                total_bytes = 0
                disconnected = False
                while True:
                    message = await receive()
                    msg_type = message.get("type")
                    if msg_type == "http.disconnect":
                        disconnected = True
                        break
                    if msg_type != "http.request":
                        continue
                    chunk = bytes(message.get("body") or b"")
                    total_bytes += len(chunk)
                    if total_bytes > active_max_bytes:
                        # Stop reading immediately without buffering oversized payloads in memory.
                        await _send_json_error(
                            send,
                            status_code=413,
                            detail="Request payload exceeds maximum allowed size.",
                            request_id=req_id,
                            extra_headers=cors_hdrs,
                        )
                        return
                    if chunk:
                        chunks.append(chunk)
                    if not message.get("more_body", False):
                        break

                if disconnected:
                    return

                full_body = b"".join(chunks)
                sent_body = False

                async def _replay_receive() -> Message:
                    nonlocal sent_body
                    if not sent_body:
                        sent_body = True
                        return {"type": "http.request", "body": full_body, "more_body": False}
                    return await receive()

                replay_receive = _replay_receive

            # 3. Inject security headers & correlation ID onto every outgoing HTTP response.
            async def _send_with_headers(message: Message) -> None:
                if message.get("type") == "http.response.start":
                    existing_headers = list(message.get("headers") or [])
                    existing_names = {k.lower() for k, _ in existing_headers}
                    for name, value in _security_headers(req_id):
                        if name not in existing_names:
                            existing_headers.append((name, value))
                    message = {**message, "headers": existing_headers}
                await send(message)

            await self.app(scope, replay_receive, _send_with_headers)
        finally:
            reset_request_id(token)
