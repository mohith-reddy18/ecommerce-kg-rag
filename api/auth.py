"""Server-side Principal & deny-by-default Persona Authorization boundary.

Separates:
  1. Authentication: opaque HMAC-signed HttpOnly session cookie (rag_sid).
  2. Persona authorization: Principal.authorized_personas (never trusts frontend input alone).
  3. Data-level permissions: enforced downstream by HybridRetriever & AST SQLValidator.

Note: No user IdP/login system exists yet in this project. In production without an IdP,
defaults to deny-by-default lowest privilege unless explicit server environment variables
(AUTHORIZED_PERSONAS or ALLOW_PERSONA_SWITCHING=true) grant broader role access.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from personas_core.registry import PersonaConfig, PersonaRegistry


class PersonaAuthorizationError(PermissionError):
    """Raised when a principal attempts to use a persona outside their granted permissions."""


@dataclass(frozen=True)
class Principal:
    """Authenticated caller identity and server-determined persona permissions."""

    session_id: str
    authorized_personas: frozenset[str]
    default_persona_id: str
    is_authenticated_user: bool = False


def _is_production_env() -> bool:
    return (
        os.environ.get("APP_ENV", "").strip().lower() == "production"
        or os.environ.get("RENDER", "").strip().lower() == "true"
    )


def _parse_persona_list(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return []
    return [item.strip().lower() for item in raw.split(",") if item.strip()]


def resolve_authorized_persona_ids(registry: PersonaRegistry) -> frozenset[str]:
    """Compute server-side permitted persona IDs for a session using deny-by-default rules."""
    all_ids = frozenset(p.id for p in registry.list_personas())
    explicit_list = _parse_persona_list(os.environ.get("AUTHORIZED_PERSONAS"))
    if explicit_list:
        allowed = all_ids.intersection(explicit_list)
        if allowed:
            return allowed
        return frozenset()

    raw_switching = (os.environ.get("ALLOW_PERSONA_SWITCHING") or "").strip().lower()
    if raw_switching in ("true", "1", "yes"):
        return all_ids
    if raw_switching in ("false", "0", "no"):
        if "customer" in all_ids:
            return frozenset({"customer"})
        return frozenset()

    if _is_production_env():
        # Deny-by-default in production: restrict anonymous cookie sessions to lowest privilege.
        if "customer" in all_ids:
            return frozenset({"customer"})
        return frozenset()

    # Local development defaults to allowing persona exploration across configured YAML roles.
    return all_ids


def resolve_request_principal(
    session_id: str,
    registry: PersonaRegistry,
    *,
    authorized_personas: frozenset[str] | None = None,
) -> Principal:
    """Build a Principal from the verified session ID and server-side authorization policy."""
    granted = (
        frozenset(p.lower() for p in authorized_personas)
        if authorized_personas is not None
        else resolve_authorized_persona_ids(registry)
    )
    if registry.default_persona_id in granted:
        default_id = registry.default_persona_id
    elif "customer" in granted:
        default_id = "customer"
    elif granted:
        default_id = sorted(granted)[0]
    else:
        default_id = ""
    return Principal(
        session_id=session_id,
        authorized_personas=granted,
        default_persona_id=default_id,
        is_authenticated_user=False,
    )


def authorize_persona(
    principal: Principal,
    requested_persona_id: str | None,
    registry: PersonaRegistry,
) -> PersonaConfig:
    """Authorize requested persona strictly against principal.authorized_personas (deny-by-default)."""
    if not principal.authorized_personas:
        raise PersonaAuthorizationError(
            "No personas are authorized for this session."
        )

    if requested_persona_id is None or not str(requested_persona_id).strip():
        target_id = principal.default_persona_id
        if not target_id or target_id not in principal.authorized_personas:
            raise PersonaAuthorizationError(
                "No default persona is authorized for this session."
            )
        return registry.get_persona(target_id)

    persona = registry.get_persona(requested_persona_id)
    if persona.id not in principal.authorized_personas:
        raise PersonaAuthorizationError(
            f"Access denied: your session is not authorized to use role '{persona.name}'."
        )
    return persona


def get_authorized_personas(
    principal: Principal,
    registry: PersonaRegistry,
) -> list[PersonaConfig]:
    """Return ONLY personas that the caller's principal is authorized to select."""
    return [p for p in registry.list_personas() if p.id in principal.authorized_personas]

