"""Zero-dependency rate limiting, request-size guard, and security headers middleware."""

from __future__ import annotations

import os
import threading
import time
from collections import deque

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from api.observability import normalize_request_id, reset_request_id, set_request_id

DEFAULT_MAX_REQUEST_BODY_BYTES = 64 * 1024  # 64 KB


class SlidingWindowRateLimiter:
    """Thread-safe bounded in-memory sliding-window rate limiter keyed by route + client."""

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
                # Evict oldest idle bucket to keep memory strictly bounded.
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


def _client_key(request: Request) -> str:
    # Always key primarily by client IP so dropping/rotating cookies cannot bypass rate limiting.
    client_host = request.client.host if request.client else "unknown"
    return f"ip:{client_host}"


class ProductionSecurityMiddleware(BaseHTTPMiddleware):
    """Adds correlation IDs, security headers, body-size limits, and route rate limiting."""

    def __init__(
        self,
        app,
        *,
        allowed_origin_set: set[str] | None = None,
        rate_limiter: SlidingWindowRateLimiter | None = None,
        max_body_bytes: int | None = None,
        chat_limit_per_min: int | None = None,
        retrieve_limit_per_min: int | None = None,
    ) -> None:
        super().__init__(app)
        self._allowed_origins = allowed_origin_set or set()
        self._limiter = rate_limiter or SlidingWindowRateLimiter()
        self._max_body_bytes = max_body_bytes or int(
            os.environ.get("MAX_REQUEST_BODY_BYTES", str(DEFAULT_MAX_REQUEST_BODY_BYTES))
        )
        self._chat_limit = chat_limit_per_min or max(
            1, int(os.environ.get("RATE_LIMIT_CHAT_PER_MINUTE", "20"))
        )
        self._retrieve_limit = retrieve_limit_per_min or max(
            1, int(os.environ.get("RATE_LIMIT_RETRIEVE_PER_MINUTE", "40"))
        )

    def _cors_headers(self, request: Request) -> dict[str, str]:
        raw_origin = (request.headers.get("origin") or "").strip()
        if raw_origin and raw_origin.rstrip("/").lower() in self._allowed_origins:
            return {
                "Access-Control-Allow-Origin": raw_origin,
                "Access-Control-Allow-Credentials": "true",
                "Vary": "Origin",
            }
        return {}

    @staticmethod
    def _apply_security_headers(response, request_id: str) -> None:
        response.headers.setdefault("X-Request-ID", request_id)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Cache-Control", "no-store")

    async def dispatch(self, request: Request, call_next):
        req_id = normalize_request_id(request.headers.get("x-request-id"))
        token = set_request_id(req_id)
        try:
            # 1. Request body size limit for mutating requests.
            if request.method in ("POST", "PUT", "PATCH"):
                content_length = request.headers.get("content-length")
                if content_length:
                    try:
                        if int(content_length) > self._max_body_bytes:
                            resp = JSONResponse(
                                status_code=413,
                                content={"detail": "Request payload exceeds maximum allowed size."},
                                headers=self._cors_headers(request),
                            )
                            self._apply_security_headers(resp, req_id)
                            return resp
                    except ValueError:
                        pass

            # 2. Sliding-window rate limiting on expensive endpoints.
            path = request.url.path
            limit_cfg: tuple[str, int] | None = None
            if request.method == "POST" and path == "/api/chat":
                limit_cfg = ("chat", self._chat_limit)
            elif request.method == "POST" and path == "/api/retrieve":
                limit_cfg = ("retrieve", self._retrieve_limit)

            if limit_cfg is not None:
                bucket_name, max_per_min = limit_cfg
                allowed, retry_after = self._limiter.allow(
                    f"{bucket_name}:{_client_key(request)}",
                    limit=max_per_min,
                    window_seconds=60.0,
                )
                if not allowed:
                    headers = {
                        **self._cors_headers(request),
                        "Retry-After": str(int(round(retry_after))),
                    }
                    resp = JSONResponse(
                        status_code=429,
                        content={"detail": "Rate limit exceeded. Please retry shortly."},
                        headers=headers,
                    )
                    self._apply_security_headers(resp, req_id)
                    return resp

            response = await call_next(request)
            self._apply_security_headers(response, req_id)
            return response
        finally:
            reset_request_id(token)

