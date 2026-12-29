"""Environment-backed configuration for the standalone PostgreSQL MCP Server."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from db.connection import PROJECT_ROOT
from db.schema_extractor import DEFAULT_SCHEMA_JSON_PATH

# Deny-by-default least-privilege ceiling (matches api/auth.py).
DEFAULT_PUBLIC_CEILING_TABLES: frozenset[str] = frozenset(
    {"categories", "products", "reviews", "coupons"}
)
DEFAULT_PUBLIC_BLOCKED_COLUMNS: frozenset[str] = frozenset(
    {"customers.email", "customers.phone", "suppliers.contact_email", "suppliers.phone"}
)
DEFAULT_ALLOWED_HOSTS: tuple[str, ...] = ("127.0.0.1:*", "localhost:*", "[::1]:*")
DEFAULT_ALLOWED_ORIGINS: tuple[str, ...] = ("http://127.0.0.1:*", "http://localhost:*")


def _parse_csv(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def _is_placeholder(val: str) -> bool:
    lowered = val.strip().lower()
    return not lowered or "your_" in lowered or "replace_with" in lowered or lowered in {"changeme", "placeholder"}


@dataclass(frozen=True)
class PGMCPServerSettings:
    """Runtime settings for pg_mcp_server (no hardcoded secrets)."""

    host: str = "127.0.0.1"
    port: int = 8002
    mcp_path: str = "/mcp"
    service_token: str = field(default="", repr=False)
    allowed_hosts: tuple[str, ...] = DEFAULT_ALLOWED_HOSTS
    allowed_origins: tuple[str, ...] = DEFAULT_ALLOWED_ORIGINS
    pg_schema: str = "public"
    schema_path: Path = DEFAULT_SCHEMA_JSON_PATH
    sql_max_rows: int = 100
    sql_timeout_seconds: float = 5.0
    pool_min_size: int = 0
    pool_max_size: int = 2
    pool_connect_timeout: float = 5.0
    max_request_body_bytes: int = 262144  # 256 KB
    # Hard server-side RBAC ceiling; callers can only narrow this, never widen it.
    ceiling_allowed_tables: frozenset[str] = DEFAULT_PUBLIC_CEILING_TABLES
    ceiling_blocked_columns: frozenset[str] = DEFAULT_PUBLIC_BLOCKED_COLUMNS
    auth_context_max_age_seconds: int = 60

    @property
    def auth_configured(self) -> bool:
        return bool(self.service_token) and not _is_placeholder(self.service_token) and len(self.service_token) >= 16


def load_pg_mcp_server_settings(env_path: Path | str | None = None) -> PGMCPServerSettings:
    """Load PostgreSQL MCP server configuration strictly from environment / .env."""
    target_env = Path(env_path) if env_path is not None else (PROJECT_ROOT / ".env")
    if target_env.exists():
        load_dotenv(target_env, override=False)

    raw_hosts = _parse_csv(os.environ.get("PG_MCP_ALLOWED_HOSTS"))
    raw_origins = _parse_csv(os.environ.get("PG_MCP_ALLOWED_ORIGINS"))
    raw_ceiling_tables = [t.lower() for t in _parse_csv(os.environ.get("PG_MCP_CEILING_TABLES"))]
    raw_ceiling_blocked = [c.lower() for c in _parse_csv(os.environ.get("PG_MCP_CEILING_BLOCKED_COLUMNS"))]

    mcp_path = (os.environ.get("PG_MCP_PATH") or "/mcp").strip() or "/mcp"
    if not mcp_path.startswith("/"):
        mcp_path = f"/{mcp_path}"

    pool_max = max(1, min(10, int(os.environ.get("PG_MCP_POOL_MAX_SIZE", "2"))))
    pool_min = max(0, min(pool_max, int(os.environ.get("PG_MCP_POOL_MIN_SIZE", "0"))))

    ceiling_tables = (
        frozenset(raw_ceiling_tables) if raw_ceiling_tables else DEFAULT_PUBLIC_CEILING_TABLES
    )
    ceiling_blocked = (
        frozenset(raw_ceiling_blocked)
        if os.environ.get("PG_MCP_CEILING_BLOCKED_COLUMNS") is not None
        else DEFAULT_PUBLIC_BLOCKED_COLUMNS
    )

    return PGMCPServerSettings(
        host=(os.environ.get("PG_MCP_HOST") or "127.0.0.1").strip() or "127.0.0.1",
        port=int(os.environ.get("PG_MCP_PORT") or os.environ.get("PORT") or "8002"),
        mcp_path=mcp_path,
        service_token=(os.environ.get("PG_MCP_SERVICE_TOKEN") or "").strip(),
        allowed_hosts=tuple(raw_hosts) if raw_hosts else DEFAULT_ALLOWED_HOSTS,
        allowed_origins=tuple(raw_origins) if raw_origins else DEFAULT_ALLOWED_ORIGINS,
        pg_schema=(os.environ.get("POSTGRES_SCHEMA") or "public").strip() or "public",
        schema_path=Path(os.environ.get("SCHEMA_JSON_PATH", str(DEFAULT_SCHEMA_JSON_PATH))),
        sql_max_rows=max(1, min(500, int(os.environ.get("SQL_MAX_ROWS", "100")))),
        sql_timeout_seconds=max(0.5, min(30.0, float(os.environ.get("SQL_TIMEOUT_SECONDS", "5.0")))),
        pool_min_size=pool_min,
        pool_max_size=pool_max,
        pool_connect_timeout=max(1.0, float(os.environ.get("PG_MCP_CONNECT_TIMEOUT_SECONDS", "5.0"))),
        max_request_body_bytes=max(1024, int(os.environ.get("PG_MCP_MAX_BODY_BYTES", "262144"))),
        ceiling_allowed_tables=ceiling_tables,
        ceiling_blocked_columns=ceiling_blocked,
        auth_context_max_age_seconds=max(10, int(os.environ.get("PG_MCP_AUTH_CTX_MAX_AGE_SECONDS", "60"))),
    )

