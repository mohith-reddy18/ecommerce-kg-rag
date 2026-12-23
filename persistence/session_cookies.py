"""Signed HttpOnly cookie session helpers without exposing secrets or IP-based identity."""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import secrets
import uuid
from dataclasses import dataclass
from typing import Literal

from fastapi import Request, Response

logger = logging.getLogger(__name__)

DEFAULT_COOKIE_NAME = "rag_sid"
DEFAULT_COOKIE_MAX_AGE_SECONDS = 30 * 24 * 60 * 60  # 30 days
_PROCESS_FALLBACK_SECRET = secrets.token_hex(32)


@dataclass(frozen=True)
class CookieSettings:
    """Environment-aware HttpOnly cookie settings for local dev and Vercel->Render production."""

    cookie_name: str
    secret_key: str
    secure: bool
    samesite: Literal["lax", "strict", "none"]
    max_age_seconds: int
    domain: str | None = None


def load_cookie_settings() -> CookieSettings:
    """Build cookie settings from environment variables."""
    cookie_name = (os.environ.get("COOKIE_NAME") or DEFAULT_COOKIE_NAME).strip() or DEFAULT_COOKIE_NAME
    configured_secret = (os.environ.get("COOKIE_SECRET") or "").strip()
    is_prod = (
        os.environ.get("APP_ENV", "").strip().lower() == "production"
        or os.environ.get("RENDER", "").strip().lower() == "true"
    )
    placeholder_secrets = {"replace_with_random_hex_secret", "changeme", "placeholder", "secret"}
    if not configured_secret or configured_secret.lower() in placeholder_secrets:
        if is_prod:
            raise ValueError(
                "COOKIE_SECRET must be set to a strong non-placeholder value in production."
            )
        logger.warning(
            "COOKIE_SECRET is not set; using an ephemeral per-process secret for local session cookies."
        )
        secret_key = _PROCESS_FALLBACK_SECRET
    else:
        secret_key = configured_secret

    raw_samesite = (os.environ.get("COOKIE_SAMESITE") or "").strip().lower()
    if raw_samesite in ("lax", "strict", "none"):
        samesite: Literal["lax", "strict", "none"] = raw_samesite  # type: ignore[assignment]
    else:
        samesite = "none" if is_prod else "lax"

    raw_secure = (os.environ.get("COOKIE_SECURE") or "").strip().lower()
    if raw_secure in ("true", "1", "yes"):
        secure = True
    elif raw_secure in ("false", "0", "no"):
        secure = False
    else:
        secure = is_prod or samesite == "none"

    if samesite == "none":
        secure = True

    max_age = max(60, int(os.environ.get("COOKIE_MAX_AGE_SECONDS", str(DEFAULT_COOKIE_MAX_AGE_SECONDS))))
    domain = (os.environ.get("COOKIE_DOMAIN") or "").strip() or None
    return CookieSettings(
        cookie_name=cookie_name,
        secret_key=secret_key,
        secure=secure,
        samesite=samesite,
        max_age_seconds=max_age,
        domain=domain,
    )


def sign_session_id(session_id: str, secret_key: str) -> str:
    """Create an HMAC-SHA256 signed opaque cookie token for a UUID session_id."""
    normalized = str(uuid.UUID(session_id))
    sig = hmac.new(secret_key.encode("utf-8"), normalized.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{normalized}.{sig}"


def verify_session_token(token: str | None, secret_key: str) -> str | None:
    """Verify signed session token and return the normalized UUID string or None."""
    if not token or "." not in token:
        return None
    raw_sid, provided_sig = token.split(".", 1)
    try:
        normalized = str(uuid.UUID(raw_sid.strip()))
    except ValueError:
        return None

    expected_sig = hmac.new(
        secret_key.encode("utf-8"), normalized.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(provided_sig.strip(), expected_sig):
        return None
    return normalized


def read_session_id_from_request(request: Request, settings: CookieSettings) -> str | None:
    """Extract and cryptographically verify the session UUID from the HttpOnly cookie."""
    token = request.cookies.get(settings.cookie_name)
    return verify_session_token(token, settings.secret_key)


def set_session_cookie(response: Response, session_id: str, settings: CookieSettings) -> None:
    """Attach the signed HttpOnly session cookie to the outgoing response."""
    token = sign_session_id(session_id, settings.secret_key)
    response.set_cookie(
        key=settings.cookie_name,
        value=token,
        max_age=settings.max_age_seconds,
        expires=settings.max_age_seconds,
        path="/",
        domain=settings.domain,
        secure=settings.secure,
        httponly=True,
        samesite=settings.samesite,
    )


def clear_session_cookie(response: Response, settings: CookieSettings) -> None:
    """Clear the session cookie in the browser (e.g., on expiration or revocation)."""
    response.delete_cookie(
        key=settings.cookie_name,
        path="/",
        domain=settings.domain,
        secure=settings.secure,
        httponly=True,
        samesite=settings.samesite,
    )

