"""Server-side Principal & deny-by-default Authorization boundary (strictly separate from Persona).

Separates:
  1. Authentication: opaque HMAC-signed HttpOnly session cookie (rag_sid) with server-side TTL/revocation.
  2. Persona authorization: Principal.authorized_personas (which domain personas may be selected).
  3. Data-level RBAC: Principal.allowed_tables / Principal.blocked_columns intersected with
     the active persona's domain scope — switching personas can NEVER grant extra database access.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from personas_core.registry import PersonaConfig, PersonaRegistry

# Deny-by-default lowest-privilege public catalog bounds used in production without an IdP.
_PUBLIC_CATALOG_TABLES: frozenset[str] = frozenset({"categories", "products", "reviews", "coupons"})
_PUBLIC_BLOCKED_COLUMNS: frozenset[str] = frozenset(
    {"customers.email", "customers.phone", "suppliers.contact_email", "suppliers.phone"}
)


class PersonaAuthorizationError(PermissionError):
    """Raised when a principal attempts to use a persona outside their granted permissions."""


@dataclass(frozen=True)
class Principal:
    """Authenticated caller identity and independent server-determined RBAC permissions."""

    session_id: str
    authorized_personas: frozenset[str]
    default_persona_id: str
    is_authenticated_user: bool = False
    # Independent RBAC data bounds (None = full authorized schema; frozenset = strict table cap).
    allowed_tables: frozenset[str] | None = None
    blocked_columns: frozenset[str] = frozenset()


def _is_production_env() -> bool:
    return (
        os.environ.get("APP_ENV", "").strip().lower() == "production"
        or os.environ.get("RENDER", "").strip().lower() == "true"
    )


def _parse_slug_list(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return []
    return [item.strip().lower() for item in raw.split(",") if item.strip()]


def _canonicalize_persona_ids(raw_ids: list[str], registry: PersonaRegistry) -> frozenset[str]:
    active_ids = {p.id for p in registry.list_personas()}
    resolved: set[str] = set()
    for raw in raw_ids:
        if raw in active_ids:
            resolved.add(raw)
        else:
            try:
                canon = registry.resolve_persona_id(raw)
                if canon in active_ids:
                    resolved.add(canon)
            except Exception:
                continue
    return frozenset(resolved)


def resolve_authorized_persona_ids(registry: PersonaRegistry) -> frozenset[str]:
    """Compute server-side permitted persona IDs for a session using deny-by-default rules."""
    all_ids = frozenset(p.id for p in registry.list_personas())
    explicit_list = _parse_slug_list(os.environ.get("AUTHORIZED_PERSONAS"))
    if explicit_list:
        return _canonicalize_persona_ids(explicit_list, registry)

    raw_switching = (os.environ.get("ALLOW_PERSONA_SWITCHING") or "").strip().lower()
    if raw_switching in ("true", "1", "yes"):
        return all_ids
    if raw_switching in ("false", "0", "no"):
        if "products" in all_ids:
            return frozenset({"products"})
        return frozenset()

    if _is_production_env():
        # Deny-by-default in production: restrict anonymous cookie sessions to lowest privilege domain.
        if "products" in all_ids:
            return frozenset({"products"})
        return frozenset()

    # Local development defaults to allowing exploration across all configured domain personas.
    return all_ids


def resolve_data_access_bounds() -> tuple[frozenset[str] | None, frozenset[str]]:
    """Compute independent RBAC table/column bounds from server env (separate from persona choice)."""
    explicit_tables = _parse_slug_list(os.environ.get("RBAC_ALLOWED_TABLES"))
    explicit_blocked = _parse_slug_list(os.environ.get("RBAC_BLOCKED_COLUMNS"))
    if explicit_tables:
        return frozenset(explicit_tables), frozenset(explicit_blocked)

    raw_switching = (os.environ.get("ALLOW_PERSONA_SWITCHING") or "").strip().lower()
    if _is_production_env() and raw_switching not in ("true", "1", "yes"):
        return _PUBLIC_CATALOG_TABLES, _PUBLIC_BLOCKED_COLUMNS | frozenset(explicit_blocked)

    return None, frozenset(explicit_blocked)


def resolve_request_principal(
    session_id: str,
    registry: PersonaRegistry,
    *,
    authorized_personas: frozenset[str] | None = None,
    allowed_tables: frozenset[str] | None = None,
    blocked_columns: frozenset[str] | None = None,
) -> Principal:
    """Build a Principal from verified session ID and independent server-side RBAC policy."""
    if authorized_personas is not None:
        granted = _canonicalize_persona_ids(list(authorized_personas), registry)
    else:
        granted = resolve_authorized_persona_ids(registry)

    if allowed_tables is None and blocked_columns is None:
        env_tables, env_blocked = resolve_data_access_bounds()
        eff_tables = env_tables
        eff_blocked = env_blocked
    else:
        eff_tables = (
            frozenset(t.strip().lower() for t in allowed_tables if t.strip())
            if allowed_tables is not None
            else None
        )
        eff_blocked = frozenset(c.strip().lower() for c in (blocked_columns or frozenset()) if c.strip())

    if registry.default_persona_id in granted:
        default_id = registry.default_persona_id
    elif "products" in granted:
        default_id = "products"
    elif granted:
        default_id = sorted(granted)[0]
    else:
        default_id = ""
    return Principal(
        session_id=session_id,
        authorized_personas=granted,
        default_persona_id=default_id,
        is_authenticated_user=False,
        allowed_tables=eff_tables,
        blocked_columns=eff_blocked,
    )


def compute_effective_permissions(
    principal: Principal | None,
    persona: PersonaConfig,
) -> tuple[frozenset[str], frozenset[str]]:
    """Intersect RBAC Principal table access with persona scope and union blocked columns.

    Guarantees switching personas (including to Overall Business Intelligence) can NEVER
    expand the caller's authorized data access.
    """
    if principal is None or principal.allowed_tables is None:
        return persona.allowed_tables, persona.blocked_columns
    effective_tables = persona.allowed_tables.intersection(principal.allowed_tables)
    effective_blocked = persona.blocked_columns.union(principal.blocked_columns)
    return effective_tables, effective_blocked


def authorize_persona(
    principal: Principal,
    requested_persona_id: str | None,
    registry: PersonaRegistry,
) -> PersonaConfig:
    """Authorize requested persona (or legacy alias) strictly against principal.authorized_personas."""
    if not principal.authorized_personas:
        raise PersonaAuthorizationError("No personas are authorized for this session.")

    if requested_persona_id is None or not str(requested_persona_id).strip():
        target_id = principal.default_persona_id
        if not target_id or target_id not in principal.authorized_personas:
            raise PersonaAuthorizationError("No default persona is authorized for this session.")
        return registry.get_persona(target_id)

    persona = registry.get_persona(requested_persona_id)
    if persona.id not in principal.authorized_personas:
        raise PersonaAuthorizationError(
            f"Access denied: your session is not authorized to use persona '{persona.name}'."
        )
    return persona


def get_authorized_personas(
    principal: Principal,
    registry: PersonaRegistry,
) -> list[PersonaConfig]:
    """Return ONLY personas that the caller's principal is authorized to select."""
    return [p for p in registry.list_personas() if p.id in principal.authorized_personas]
