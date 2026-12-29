"""Service-to-service Bearer auth, signed RBAC context envelope, and request-scoped ContextVar."""

from __future__ import annotations

import base64
import contextvars
import hashlib
import hmac
import json
import time
from dataclasses import dataclass
from typing import Any

AUTH_CONTEXT_HEADER = "x-mcp-auth-context"
_DOMAIN_SEP = b"pg-mcp-auth-context-v1"
_MAX_ENVELOPE_LEN = 8192


class AuthContextError(ValueError):
    """Raised when an incoming signed RBAC authorization envelope is invalid or expired."""


@dataclass(frozen=True)
class VerifiedMCPAuthContext:
    """Verified per-request authorization bounds resolved server-side (never client-asserted)."""

    allowed_tables: frozenset[str]
    blocked_columns: frozenset[str]
    role_name: str = "service_default"
    request_id: str = "-"


_ACTIVE_AUTH_CTX: contextvars.ContextVar[VerifiedMCPAuthContext | None] = contextvars.ContextVar(
    "pg_mcp_auth_context", default=None
)


def get_active_auth_context() -> VerifiedMCPAuthContext | None:
    return _ACTIVE_AUTH_CTX.get()


def set_active_auth_context(ctx: VerifiedMCPAuthContext) -> contextvars.Token[VerifiedMCPAuthContext | None]:
    return _ACTIVE_AUTH_CTX.set(ctx)


def reset_active_auth_context(token: contextvars.Token[VerifiedMCPAuthContext | None]) -> None:
    _ACTIVE_AUTH_CTX.reset(token)


def _derive_signing_key(service_token: str) -> bytes:
    """Domain-separate the HMAC envelope signing key from the raw bearer token."""
    return hmac.new(service_token.encode("utf-8"), _DOMAIN_SEP, hashlib.sha256).digest()


def verify_bearer_token(auth_header: str | None, expected_token: str) -> bool:
    """Constant-time validation of 'Authorization: Bearer <token>'."""
    if not auth_header or not expected_token:
        return False
    parts = auth_header.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return False
    supplied = parts[1].strip()
    if not supplied:
        return False
    return hmac.compare_digest(supplied.encode("utf-8"), expected_token.encode("utf-8"))


def sign_auth_context(
    *,
    service_token: str,
    allowed_tables: frozenset[str] | set[str] | list[str] | None,
    blocked_columns: frozenset[str] | set[str] | list[str] | None,
    role_name: str,
    request_id: str = "-",
    issued_at: int | None = None,
) -> str:
    """Create a domain-separated HMAC-SHA256 signed RBAC envelope for service-to-service calls."""
    payload: dict[str, Any] = {
        "allowed_tables": (
            sorted({str(t).strip().lower() for t in allowed_tables if str(t).strip()})
            if allowed_tables is not None
            else None
        ),
        "blocked_columns": sorted(
            {str(c).strip().lower() for c in (blocked_columns or ()) if str(c).strip()}
        ),
        "role": str(role_name or "current role").strip()[:80],
        "rid": str(request_id or "-").strip()[:64],
        "iat": int(issued_at if issued_at is not None else time.time()),
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    b64 = base64.urlsafe_b64encode(raw).decode("ascii")
    sig = hmac.new(_derive_signing_key(service_token), b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{b64}.{sig}"


def verify_and_resolve_auth_context(
    *,
    envelope: str | None,
    service_token: str,
    ceiling_allowed_tables: frozenset[str],
    ceiling_blocked_columns: frozenset[str],
    max_age_seconds: int = 60,
    fallback_request_id: str = "-",
) -> VerifiedMCPAuthContext:
    """Verify optional HMAC envelope and ALWAYS intersect with the server's own hard RBAC ceiling.

    Missing envelope -> deny-by-default server ceiling.
    Present envelope with invalid/expired signature -> raises AuthContextError (HTTP 401).
    """
    if not envelope or not envelope.strip():
        return VerifiedMCPAuthContext(
            allowed_tables=ceiling_allowed_tables,
            blocked_columns=ceiling_blocked_columns,
            role_name="default_restricted",
            request_id=fallback_request_id,
        )

    cleaned = envelope.strip()
    if len(cleaned) > _MAX_ENVELOPE_LEN or "." not in cleaned:
        raise AuthContextError("Malformed auth context envelope.")

    b64_part, sig_part = cleaned.split(".", 1)
    expected_sig = hmac.new(
        _derive_signing_key(service_token), b64_part.encode("ascii"), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(sig_part.encode("utf-8"), expected_sig.encode("utf-8")):
        raise AuthContextError("Invalid auth context signature.")

    try:
        padded = b64_part + "=" * (-len(b64_part) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
    except Exception as exc:
        raise AuthContextError("Unparseable auth context payload.") from exc

    if not isinstance(payload, dict):
        raise AuthContextError("Auth context payload must be a JSON object.")

    iat = payload.get("iat")
    if not isinstance(iat, int):
        raise AuthContextError("Auth context missing valid iat timestamp.")
    now = int(time.time())
    if now - iat > max_age_seconds or iat - now > 15:
        raise AuthContextError("Auth context envelope expired.")

    raw_tables = payload.get("allowed_tables")
    if raw_tables is None:
        eff_tables = ceiling_allowed_tables
    elif isinstance(raw_tables, list):
        signed_tables = frozenset(str(t).strip().lower() for t in raw_tables if str(t).strip())
        # Strictly intersect so a caller can NEVER widen beyond the server's hard ceiling.
        eff_tables = ceiling_allowed_tables.intersection(signed_tables)
    else:
        raise AuthContextError("Invalid allowed_tables field in auth context.")

    raw_blocked = payload.get("blocked_columns")
    if raw_blocked is None:
        signed_blocked: frozenset[str] = frozenset()
    elif isinstance(raw_blocked, list):
        signed_blocked = frozenset(str(c).strip().lower() for c in raw_blocked if str(c).strip())
    else:
        raise AuthContextError("Invalid blocked_columns field in auth context.")

    eff_blocked = ceiling_blocked_columns.union(signed_blocked)
    role_name = str(payload.get("role") or "authenticated_service").strip()[:80]
    rid = str(payload.get("rid") or fallback_request_id).strip()[:64] or fallback_request_id

    return VerifiedMCPAuthContext(
        allowed_tables=eff_tables,
        blocked_columns=eff_blocked,
        role_name=role_name,
        request_id=rid,
    )

