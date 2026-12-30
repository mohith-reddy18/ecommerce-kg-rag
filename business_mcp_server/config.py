"""Environment-backed configuration for the unauthenticated Business Tools MCP Server."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

from db.connection import PROJECT_ROOT
from db.schema_extractor import DEFAULT_SCHEMA_JSON_PATH

# Exact five approved PostgreSQL business tools exposed to external MCP clients.
APPROVED_BUSINESS_MCP_TOOLS: tuple[str, ...] = (
    "browse_active_catalog",
    "analyze_product_performance",
    "rollup_category_hierarchy",
    "summarize_product_reviews",
    "list_active_offers",
)

# Optional read-only PDF RAG tools proxied to the existing FastAPI backend.
APPROVED_PDF_MCP_TOOLS: tuple[str, ...] = (
    "list_pdf_documents",
    "search_pdf_documents",
)

# Minimal tables strictly required by the five approved read-only tools (zero PII tables).
DEFAULT_ALLOWED_TABLES: frozenset[str] = frozenset(
    {"categories", "products", "reviews", "coupons", "order_items"}
)
DEFAULT_BLOCKED_COLUMNS: frozenset[str] = frozenset(
    {"customers.email", "customers.phone", "suppliers.contact_email", "suppliers.phone"}
)
DEFAULT_ALLOWED_HOSTS: tuple[str, ...] = ("127.0.0.1:*", "localhost:*", "[::1]:*")
DEFAULT_ALLOWED_ORIGINS: tuple[str, ...] = ("https://claude.ai", "http://127.0.0.1:*", "http://localhost:*")
DEFAULT_PDF_BACKEND_TIMEOUT_SECONDS = 30.0


def _parse_csv(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def _validate_base_url(raw_url: str) -> str:
    cleaned = raw_url.strip().rstrip("/")
    if not cleaned:
        return ""
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("PDF_BACKEND_BASE_URL must be a valid http:// or https:// URL.")
    return f"{parsed.scheme.lower()}://{parsed.netloc}{parsed.path.rstrip('/')}"


@dataclass(frozen=True)
class BusinessMCPServerSettings:
    """Runtime settings for the unauthenticated Streamable HTTP Business Tools MCP Server."""

    host: str = "127.0.0.1"
    port: int = 8003
    mcp_path: str = "/mcp"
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
    allowed_tables: frozenset[str] = DEFAULT_ALLOWED_TABLES
    blocked_columns: frozenset[str] = DEFAULT_BLOCKED_COLUMNS
    role_name: str = "Public Catalog MCP"
    # Optional Approach B HTTP proxy to the existing FastAPI PDF RAG backend.
    pdf_backend_base_url: str = ""
    pdf_backend_api_key: str = field(default="", repr=False)
    pdf_backend_timeout_seconds: float = DEFAULT_PDF_BACKEND_TIMEOUT_SECONDS
    pdf_max_response_bytes: int = 1_048_576  # 1 MB cap on backend PDF JSON responses

    @property
    def pdf_integration_enabled(self) -> bool:
        return bool(self.pdf_backend_base_url)


def load_business_mcp_server_settings(env_path: Path | str | None = None) -> BusinessMCPServerSettings:
    """Load settings exclusively from environment variables / .env."""
    target_env = Path(env_path) if env_path is not None else (PROJECT_ROOT / ".env")
    if target_env.exists():
        load_dotenv(target_env, override=False)

    mcp_path = (os.environ.get("BUSINESS_MCP_PATH") or "/mcp").strip() or "/mcp"
    if not mcp_path.startswith("/"):
        mcp_path = f"/{mcp_path}"

    raw_hosts = _parse_csv(os.environ.get("BUSINESS_MCP_ALLOWED_HOSTS"))
    raw_origins = _parse_csv(os.environ.get("BUSINESS_MCP_ALLOWED_ORIGINS"))
    raw_tables = [t.lower() for t in _parse_csv(os.environ.get("BUSINESS_MCP_ALLOWED_TABLES"))]
    raw_blocked = [c.lower() for c in _parse_csv(os.environ.get("BUSINESS_MCP_BLOCKED_COLUMNS"))]

    pool_max = max(1, min(10, int(os.environ.get("BUSINESS_MCP_POOL_MAX_SIZE", "2"))))
    pool_min = max(0, min(pool_max, int(os.environ.get("BUSINESS_MCP_POOL_MIN_SIZE", "0"))))

    raw_pdf_url = os.environ.get("PDF_BACKEND_BASE_URL") or ""
    pdf_base_url = _validate_base_url(raw_pdf_url) if raw_pdf_url.strip() else ""
    pdf_timeout = max(
        1.0,
        min(
            120.0,
            float(os.environ.get("PDF_BACKEND_TIMEOUT_SECONDS", str(DEFAULT_PDF_BACKEND_TIMEOUT_SECONDS))),
        ),
    )

    return BusinessMCPServerSettings(
        host=(os.environ.get("BUSINESS_MCP_HOST") or "127.0.0.1").strip() or "127.0.0.1",
        port=int(os.environ.get("BUSINESS_MCP_PORT") or os.environ.get("PORT") or "8003"),
        mcp_path=mcp_path,
        allowed_hosts=tuple(raw_hosts) if raw_hosts else DEFAULT_ALLOWED_HOSTS,
        allowed_origins=tuple(raw_origins) if raw_origins else DEFAULT_ALLOWED_ORIGINS,
        pg_schema=(os.environ.get("POSTGRES_SCHEMA") or "public").strip() or "public",
        schema_path=Path(os.environ.get("SCHEMA_JSON_PATH", str(DEFAULT_SCHEMA_JSON_PATH))),
        sql_max_rows=max(1, min(500, int(os.environ.get("SQL_MAX_ROWS", "100")))),
        sql_timeout_seconds=max(0.5, min(30.0, float(os.environ.get("SQL_TIMEOUT_SECONDS", "5.0")))),
        pool_min_size=pool_min,
        pool_max_size=pool_max,
        pool_connect_timeout=max(1.0, float(os.environ.get("BUSINESS_MCP_CONNECT_TIMEOUT_SECONDS", "5.0"))),
        max_request_body_bytes=max(1024, int(os.environ.get("BUSINESS_MCP_MAX_BODY_BYTES", "262144"))),
        # Intersect operator override with the default 5-table ceiling so private tables can never be opened.
        allowed_tables=(
            DEFAULT_ALLOWED_TABLES.intersection(raw_tables) if raw_tables else DEFAULT_ALLOWED_TABLES
        ),
        blocked_columns=(
            DEFAULT_BLOCKED_COLUMNS.union(raw_blocked) if raw_blocked else DEFAULT_BLOCKED_COLUMNS
        ),
        pdf_backend_base_url=pdf_base_url,
        pdf_backend_api_key=(os.environ.get("PDF_BACKEND_API_KEY") or "").strip(),
        pdf_backend_timeout_seconds=pdf_timeout,
    )
