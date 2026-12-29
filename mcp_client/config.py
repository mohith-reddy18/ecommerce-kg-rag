"""Environment-backed configuration for the FastAPI PostgreSQL MCP Client."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

from db.connection import PROJECT_ROOT


def _parse_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def validate_mcp_url(raw_url: str) -> str:
    cleaned = raw_url.strip()
    if not cleaned:
        return ""
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("PG_MCP_SERVER_URL must be a valid http:// or https:// URL.")
    return cleaned


@dataclass(frozen=True)
class PGMCPClientSettings:
    """Client connection settings loaded strictly from env vars (no hardcoded secrets/URLs)."""

    enabled: bool = False
    server_url: str = ""
    service_token: str = field(default="", repr=False)
    timeout_seconds: float = 8.0
    fallback_direct: bool = True
    tool_cache_ttl_seconds: float = 60.0

    @property
    def is_configured(self) -> bool:
        return bool(self.server_url) and bool(self.service_token)


def load_pg_mcp_client_settings(env_path: Path | str | None = None) -> PGMCPClientSettings:
    """Load PostgreSQL MCP client settings from .env / environment variables."""
    target_env = Path(env_path) if env_path is not None else (PROJECT_ROOT / ".env")
    if target_env.exists():
        load_dotenv(target_env, override=False)

    enabled = _parse_bool(os.environ.get("PG_MCP_ENABLED"), default=False)
    raw_url = os.environ.get("PG_MCP_SERVER_URL") or ""
    server_url = validate_mcp_url(raw_url) if raw_url.strip() else ""
    token = (os.environ.get("PG_MCP_SERVICE_TOKEN") or "").strip()
    timeout_s = max(1.0, min(60.0, float(os.environ.get("PG_MCP_TIMEOUT_SECONDS", "8.0"))))
    fallback_direct = _parse_bool(os.environ.get("PG_MCP_FALLBACK_DIRECT"), default=True)
    cache_ttl = max(0.0, float(os.environ.get("PG_MCP_TOOL_CACHE_TTL_SECONDS", "60.0")))

    return PGMCPClientSettings(
        enabled=enabled,
        server_url=server_url,
        service_token=token,
        timeout_seconds=timeout_s,
        fallback_direct=fallback_direct,
        tool_cache_ttl_seconds=cache_ttl,
    )

