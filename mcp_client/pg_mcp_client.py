"""Streamable HTTP MCP Client (mcp==2.4.1) with dynamic discovery, auth, and controlled fallback."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Generator
from urllib.parse import urlparse

import httpx2
from mcp import Client

from api.observability import get_request_id, log_event
from mcp_client.config import PGMCPClientSettings, load_pg_mcp_client_settings
from pg_mcp_server.auth import AUTH_CONTEXT_HEADER, sign_auth_context
from sql_guard.executor import ReadOnlyPostgresExecutor, SQLExecutionResult
from sql_guard.validator import ValidatedSQL

logger = logging.getLogger("mcp_client")

EXECUTE_TOOL_NAME = "execute_validated_select"
DESCRIBE_TABLES_TOOL_NAME = "describe_authorized_tables"
HEALTH_TOOL_NAME = "pg_health_check"
EXPECTED_PG_MCP_TOOLS: frozenset[str] = frozenset(
    {EXECUTE_TOOL_NAME, DESCRIBE_TABLES_TOOL_NAME, HEALTH_TOOL_NAME}
)


class MCPClientError(RuntimeError):
    """Raised when the MCP transport/server is unavailable, unauthorized, or returns invalid data."""


class _ServiceBearerAndRBACAuth(httpx2.Auth):
    """Attach Bearer service token, HMAC-signed RBAC context, and request ID on every MCP call."""

    def __init__(
        self,
        *,
        service_token: str,
        allowed_tables: frozenset[str] | None,
        blocked_columns: frozenset[str],
        role_name: str,
        request_id: str,
    ) -> None:
        self._service_token = service_token
        self._allowed_tables = allowed_tables
        self._blocked_columns = blocked_columns
        self._role_name = role_name
        self._request_id = request_id

    def auth_flow(self, request: httpx2.Request) -> Generator[httpx2.Request, httpx2.Response, None]:
        request.headers["Authorization"] = f"Bearer {self._service_token}"
        request.headers["X-Request-Id"] = self._request_id
        request.headers[AUTH_CONTEXT_HEADER] = sign_auth_context(
            service_token=self._service_token,
            allowed_tables=self._allowed_tables,
            blocked_columns=self._blocked_columns,
            role_name=self._role_name,
            request_id=self._request_id,
        )
        yield request


def _flatten_error(exc: BaseException) -> str:
    if isinstance(exc, BaseExceptionGroup):
        parts: list[str] = []
        for sub in exc.exceptions:
            msg = _flatten_error(sub)
            if msg and msg not in parts:
                parts.append(msg)
        return "; ".join(parts) or type(exc).__name__
    msg = str(exc).strip()
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__


def _extract_result_text(call_result: Any) -> str:
    parts: list[str] = []
    for item in getattr(call_result, "content", None) or []:
        text = getattr(item, "text", None)
        if text is not None:
            parts.append(str(text))
    if parts:
        return "".join(parts)
    structured = getattr(call_result, "structured_content", None)
    if structured is not None:
        return json.dumps(structured, ensure_ascii=False)
    return ""


def _parse_json_object(raw_text: str, *, context: str) -> dict[str, Any]:
    if not raw_text:
        raise MCPClientError(f"Empty MCP response for {context}.")
    try:
        parsed = json.loads(raw_text)
    except (ValueError, TypeError) as exc:
        raise MCPClientError(f"Malformed JSON from MCP server for {context}.") from exc
    if not isinstance(parsed, dict):
        raise MCPClientError(f"Expected JSON object from MCP server for {context}.")
    return parsed


def _run_coro_sync(coro: Any, *, timeout_seconds: float) -> Any:
    """Execute an async MCP operation cleanly from sync code (safe inside/outside running loops)."""
    try:
        asyncio.get_running_loop()
        loop_running = True
    except RuntimeError:
        loop_running = False

    if not loop_running:
        return asyncio.run(asyncio.wait_for(coro, timeout=timeout_seconds))

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(lambda: asyncio.run(asyncio.wait_for(coro, timeout=timeout_seconds)))
        return future.result(timeout=timeout_seconds + 2.0)


@dataclass(frozen=True)
class DiscoveredMCPTool:
    """Validated metadata for a tool discovered via MCP tools/list."""

    name: str
    description: str
    input_schema: dict[str, Any]


class PostgresMCPClient:
    """Streamable HTTP MCP client connecting FastAPI/LangGraph to pg_mcp_server."""

    def __init__(self, settings: PGMCPClientSettings | None = None) -> None:
        self.settings = settings or load_pg_mcp_client_settings()
        self._cache_lock = threading.Lock()
        self._cached_tools: dict[str, DiscoveredMCPTool] = {}
        self._cache_expires_at: float = 0.0

    def _build_auth(
        self,
        *,
        allowed_tables: frozenset[str] | None,
        blocked_columns: frozenset[str],
        role_name: str,
        request_id: str,
    ) -> _ServiceBearerAndRBACAuth:
        if not self.settings.is_configured:
            raise MCPClientError(
                "PostgreSQL MCP client is not configured (set PG_MCP_SERVER_URL and PG_MCP_SERVICE_TOKEN)."
            )
        return _ServiceBearerAndRBACAuth(
            service_token=self.settings.service_token,
            allowed_tables=allowed_tables,
            blocked_columns=blocked_columns,
            role_name=role_name,
            request_id=request_id,
        )

    def _validate_discovered_tools(self, raw_tools: list[Any]) -> dict[str, DiscoveredMCPTool]:
        discovered: dict[str, DiscoveredMCPTool] = {}
        for item in raw_tools:
            name = str(getattr(item, "name", "") or "").strip()
            if not name:
                continue
            raw_schema = getattr(item, "input_schema", None) or getattr(item, "inputSchema", None) or {}
            schema = raw_schema if isinstance(raw_schema, dict) else {}
            if name in EXPECTED_PG_MCP_TOOLS:
                if schema.get("type") not in (None, "object"):
                    raise MCPClientError(f"Unexpected inputSchema type for MCP tool '{name}'.")
                discovered[name] = DiscoveredMCPTool(
                    name=name,
                    description=str(getattr(item, "description", "") or ""),
                    input_schema=schema,
                )
        if EXECUTE_TOOL_NAME not in discovered:
            raise MCPClientError(
                f"PostgreSQL MCP server is missing required tool '{EXECUTE_TOOL_NAME}'."
            )
        return discovered

    async def _discover_tools_async(
        self,
        *,
        allowed_tables: frozenset[str] | None,
        blocked_columns: frozenset[str],
        role_name: str,
        request_id: str,
        force_refresh: bool = False,
    ) -> dict[str, DiscoveredMCPTool]:
        if not force_refresh and self.settings.tool_cache_ttl_seconds > 0:
            with self._cache_lock:
                if self._cached_tools and time.monotonic() < self._cache_expires_at:
                    return dict(self._cached_tools)

        auth = self._build_auth(
            allowed_tables=allowed_tables,
            blocked_columns=blocked_columns,
            role_name=role_name,
            request_id=request_id,
        )
        try:
            async with Client(
                self.settings.server_url,
                read_timeout_seconds=self.settings.timeout_seconds,
                auth=auth,
            ) as client:
                resp = await client.list_tools()
                validated = self._validate_discovered_tools(list(getattr(resp, "tools", None) or []))
        except MCPClientError:
            raise
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt):
                raise
            raise MCPClientError(f"MCP tools/list failed: {_flatten_error(exc)}") from exc

        if self.settings.tool_cache_ttl_seconds > 0:
            with self._cache_lock:
                self._cached_tools = dict(validated)
                self._cache_expires_at = time.monotonic() + self.settings.tool_cache_ttl_seconds
        return validated

    def discover_tools(
        self,
        *,
        allowed_tables: frozenset[str] | None = None,
        blocked_columns: frozenset[str] = frozenset(),
        role_name: str = "service_client",
        force_refresh: bool = False,
    ) -> dict[str, DiscoveredMCPTool]:
        """Discover and validate expected database tools via Streamable HTTP tools/list."""
        rid = get_request_id()
        return _run_coro_sync(
            self._discover_tools_async(
                allowed_tables=allowed_tables,
                blocked_columns=blocked_columns,
                role_name=role_name,
                request_id=rid,
                force_refresh=force_refresh,
            ),
            timeout_seconds=self.settings.timeout_seconds,
        )

    async def _call_tool_async(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        allowed_tables: frozenset[str] | None,
        blocked_columns: frozenset[str],
        role_name: str,
        request_id: str,
    ) -> dict[str, Any]:
        if tool_name not in EXPECTED_PG_MCP_TOOLS:
            raise MCPClientError(f"Refusing to call unapproved MCP tool '{tool_name}'.")

        auth = self._build_auth(
            allowed_tables=allowed_tables,
            blocked_columns=blocked_columns,
            role_name=role_name,
            request_id=request_id,
        )
        try:
            async with Client(
                self.settings.server_url,
                read_timeout_seconds=self.settings.timeout_seconds,
                auth=auth,
            ) as client:
                # Ensure tool exists via cached tools/list discovery before calling.
                with self._cache_lock:
                    cached_valid = bool(self._cached_tools) and time.monotonic() < self._cache_expires_at
                    known_tools = dict(self._cached_tools) if cached_valid else {}
                if not known_tools:
                    listed = await client.list_tools()
                    known_tools = self._validate_discovered_tools(list(getattr(listed, "tools", None) or []))
                    if self.settings.tool_cache_ttl_seconds > 0:
                        with self._cache_lock:
                            self._cached_tools = dict(known_tools)
                            self._cache_expires_at = time.monotonic() + self.settings.tool_cache_ttl_seconds

                if tool_name not in known_tools:
                    raise MCPClientError(f"MCP server does not expose tool '{tool_name}'.")

                call_res = await client.call_tool(tool_name, arguments)
        except MCPClientError:
            raise
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt):
                raise
            raise MCPClientError(f"MCP tools/call '{tool_name}' failed: {_flatten_error(exc)}") from exc

        if getattr(call_res, "is_error", False):
            err_text = _extract_result_text(call_res)[:240]
            raise MCPClientError(f"MCP tool '{tool_name}' returned error: {err_text or 'unknown error'}")

        raw_text = _extract_result_text(call_res)
        return _parse_json_object(raw_text, context=tool_name)

    def execute_validated_sql(
        self,
        validated: ValidatedSQL,
        *,
        allowed_tables: frozenset[str] | None,
        blocked_columns: frozenset[str],
        role_name: str,
        explanation: str = "",
    ) -> SQLExecutionResult:
        """Execute a ValidatedSQL query via MCP tools/call (raises MCPClientError on transport/auth failure)."""
        t0 = time.monotonic()
        rid = get_request_id()
        params: list[Any] | dict[str, Any] | None = None
        if isinstance(validated.parameters, list):
            params = list(validated.parameters)
        elif isinstance(validated.parameters, dict):
            params = dict(validated.parameters)
        elif validated.parameters is not None:
            raise MCPClientError("SQL parameters must be a list, dict, or None.")

        payload = _run_coro_sync(
            self._call_tool_async(
                EXECUTE_TOOL_NAME,
                {
                    "sql": validated.original_sql,
                    "parameters": params,
                    "explanation": explanation[:240],
                },
                allowed_tables=allowed_tables,
                blocked_columns=blocked_columns,
                role_name=role_name,
                request_id=rid,
            ),
            timeout_seconds=self.settings.timeout_seconds,
        )

        # Verify expected response shape from pg_mcp_server.
        if "success" not in payload or not isinstance(payload.get("success"), bool):
            raise MCPClientError("Malformed execute_validated_select response: missing boolean 'success'.")

        elapsed_ms = float(payload.get("duration_ms") or ((time.monotonic() - t0) * 1000.0))
        return SQLExecutionResult(
            success=bool(payload["success"]),
            sql=str(payload.get("sql") or validated.validated_sql),
            columns=list(payload.get("columns") or []),
            rows=list(payload.get("rows") or []),
            row_count=int(payload.get("row_count") or 0),
            duration_ms=elapsed_ms,
            truncated=bool(payload.get("truncated") or False),
            error=(str(payload["error"]) if payload.get("error") is not None else None),
        )

    def describe_authorized_tables(
        self,
        *,
        allowed_tables: frozenset[str] | None,
        blocked_columns: frozenset[str],
        role_name: str,
    ) -> dict[str, Any]:
        """Call describe_authorized_tables over Streamable HTTP MCP."""
        rid = get_request_id()
        return _run_coro_sync(
            self._call_tool_async(
                DESCRIBE_TABLES_TOOL_NAME,
                {},
                allowed_tables=allowed_tables,
                blocked_columns=blocked_columns,
                role_name=role_name,
                request_id=rid,
            ),
            timeout_seconds=self.settings.timeout_seconds,
        )

    def check_health(self, *, timeout_seconds: float = 3.0) -> tuple[bool, str]:
        """Probe the MCP server /healthz endpoint without exposing secrets."""
        if not self.settings.server_url:
            return False, "PG_MCP_SERVER_URL is not configured."
        parsed = urlparse(self.settings.server_url)
        health_url = f"{parsed.scheme}://{parsed.netloc}/healthz"
        try:
            resp = httpx2.get(health_url, timeout=timeout_seconds)
            if resp.status_code == 200:
                return True, f"MCP server reachable at {parsed.netloc}."
            return False, f"MCP server returned HTTP {resp.status_code}."
        except Exception as exc:
            return False, f"MCP server unreachable ({type(exc).__name__})."

    def close(self) -> None:
        with self._cache_lock:
            self._cached_tools.clear()
            self._cache_expires_at = 0.0


class MCPBackedSQLExecutor:
    """Drop-in executor adapter routing ValidatedSQL through Streamable HTTP MCP with controlled fallback.

    NEVER duplicates a query when the MCP server already answered (e.g. validation/RBAC/SQL errors).
    Falls back to the existing ReadOnlyPostgresExecutor ONLY on MCP transport/auth/timeout unavailability
    when fallback_direct=True.
    """

    def __init__(
        self,
        *,
        mcp_client: PostgresMCPClient,
        fallback_executor: ReadOnlyPostgresExecutor,
        allowed_tables: frozenset[str] | None,
        blocked_columns: frozenset[str],
        role_name: str,
        fallback_direct: bool | None = None,
    ) -> None:
        self._mcp_client = mcp_client
        self._fallback_executor = fallback_executor
        self._allowed_tables = allowed_tables
        self._blocked_columns = blocked_columns
        self._role_name = role_name
        self._fallback_direct = (
            mcp_client.settings.fallback_direct if fallback_direct is None else bool(fallback_direct)
        )
        self.last_execution_path: str = "mcp"

    def execute(self, validated: ValidatedSQL) -> SQLExecutionResult:
        if not isinstance(validated, ValidatedSQL):
            raise TypeError("MCPBackedSQLExecutor.execute() requires a ValidatedSQL instance.")

        t0 = time.monotonic()
        try:
            result = self._mcp_client.execute_validated_sql(
                validated,
                allowed_tables=self._allowed_tables,
                blocked_columns=self._blocked_columns,
                role_name=self._role_name,
            )
            self.last_execution_path = "mcp"
            log_event(
                logger,
                logging.INFO if result.success else logging.WARNING,
                "db.query_executed",
                execution_path="mcp",
                role=self._role_name,
                success=result.success,
                row_count=result.row_count,
                duration_ms=round(result.duration_ms, 2),
            )
            return result
        except (MCPClientError, TimeoutError, OSError) as exc:
            err_summary = _flatten_error(exc)[:200]
            if not self._fallback_direct:
                self.last_execution_path = "mcp_failed"
                log_event(
                    logger,
                    logging.ERROR,
                    "db.mcp_failed_no_fallback",
                    execution_path="mcp_failed",
                    role=self._role_name,
                    error=type(exc).__name__,
                )
                return SQLExecutionResult(
                    success=False,
                    sql=validated.validated_sql,
                    duration_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    error=f"PostgreSQL MCP execution unavailable: {err_summary}",
                )

            log_event(
                logger,
                logging.WARNING,
                "db.mcp_fallback_direct",
                execution_path="direct_fallback",
                role=self._role_name,
                reason=type(exc).__name__,
            )
            fallback_res = self._fallback_executor.execute(validated)
            self.last_execution_path = "direct_fallback"
            log_event(
                logger,
                logging.INFO if fallback_res.success else logging.WARNING,
                "db.query_executed",
                execution_path="direct_fallback",
                role=self._role_name,
                success=fallback_res.success,
                row_count=fallback_res.row_count,
                duration_ms=round(fallback_res.duration_ms, 2),
            )
            return fallback_res

    def close(self) -> None:
        # Does not close shared fallback executor or mcp_client owned by service.
        return None

