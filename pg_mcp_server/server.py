"""Standalone hardened PostgreSQL MCP Server over Streamable HTTP (mcp==2.4.1).

Reuses the repository's existing:
  - db.pg_connection.PostgresPoolManager(readonly=True)  (READONLY_DATABASE_URL only)
  - sql_guard.validator.SQLValidator                     (sqlglot AST + table/column RBAC)
  - sql_guard.executor.ReadOnlyPostgresExecutor          (BEGIN READ ONLY + statement_timeout)

Never exposes unrestricted SQL execution, write operations, or secrets.
Run independently via:
  uvicorn pg_mcp_server.server:app --host 127.0.0.1 --port 8002
or:
  python -m pg_mcp_server.server
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
import time
from collections.abc import AsyncIterator
from typing import Any

import uvicorn
from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from db.pg_connection import PostgresConfigError, PostgresConnectionError, PostgresPoolManager
from pg_mcp_server.auth import (
    AUTH_CONTEXT_HEADER,
    AuthContextError,
    VerifiedMCPAuthContext,
    get_active_auth_context,
    reset_active_auth_context,
    set_active_auth_context,
    verify_and_resolve_auth_context,
    verify_bearer_token,
)
from pg_mcp_server.config import PGMCPServerSettings, load_pg_mcp_server_settings
from pg_mcp_server.logging_utils import (
    log_event,
    normalize_request_id,
    reset_request_id,
    set_request_id,
)
from sql_guard.executor import ReadOnlyPostgresExecutor
from sql_guard.validator import SQLValidationError, SQLValidator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("pg_mcp_server")


def _headers_map(scope: Scope) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in scope.get("headers") or []:
        out[k.decode("latin-1").lower()] = v.decode("latin-1")
    return out


async def _send_json(send: Send, status_code: int, payload: dict[str, Any], request_id: str) -> None:
    body = json.dumps(payload).encode("utf-8")
    headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("latin-1")),
        (b"x-request-id", request_id.encode("latin-1")),
        (b"x-content-type-options", b"nosniff"),
        (b"cache-control", b"no-store"),
    ]
    await send({"type": "http.response.start", "status": status_code, "headers": headers})
    await send({"type": "http.response.body", "body": body, "more_body": False})


class _PGMCPAuthMiddleware:
    """Pure ASGI middleware enforcing service-to-service Bearer auth, signed RBAC, body limits, and logging."""

    def __init__(self, app: ASGIApp, settings: PGMCPServerSettings) -> None:
        self.app = app
        self._settings = settings

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path") or "/")
        headers = _headers_map(scope)
        req_id = normalize_request_id(headers.get("x-request-id"))
        req_token = set_request_id(req_id)

        try:
            # Lightweight unauthenticated liveness/readiness probe for Render health checks.
            if path == "/healthz":
                await self.app(scope, receive, send)
                return

            # Fail-closed: never expose /mcp without a configured strong service token.
            if not self._settings.auth_configured:
                log_event(logger, logging.ERROR, "pg_mcp.auth_unconfigured", path=path)
                await _send_json(
                    send,
                    503,
                    {"detail": "PostgreSQL MCP Server authentication is not configured."},
                    req_id,
                )
                return

            if not verify_bearer_token(headers.get("authorization"), self._settings.service_token):
                log_event(logger, logging.WARNING, "pg_mcp.auth_rejected", path=path)
                await _send_json(send, 401, {"detail": "Unauthorized."}, req_id)
                return

            try:
                auth_ctx = verify_and_resolve_auth_context(
                    envelope=headers.get(AUTH_CONTEXT_HEADER),
                    service_token=self._settings.service_token,
                    ceiling_allowed_tables=self._settings.ceiling_allowed_tables,
                    ceiling_blocked_columns=self._settings.ceiling_blocked_columns,
                    max_age_seconds=self._settings.auth_context_max_age_seconds,
                    fallback_request_id=req_id,
                )
            except AuthContextError as exc:
                log_event(logger, logging.WARNING, "pg_mcp.auth_context_rejected", reason=str(exc))
                await _send_json(send, 401, {"detail": "Invalid authorization context."}, req_id)
                return

            # Streaming request-body size limit (handles chunked requests without Content-Length).
            max_bytes = self._settings.max_request_body_bytes
            received_bytes = 0
            raw_cl = headers.get("content-length")
            if raw_cl and raw_cl.isdigit() and int(raw_cl) > max_bytes:
                await _send_json(send, 413, {"detail": "Request body too large."}, req_id)
                return

            chunks: list[Message] = []
            while True:
                msg = await receive()
                if msg["type"] != "http.request":
                    chunks.append(msg)
                    break
                body_part = msg.get("body", b"") or b""
                received_bytes += len(body_part)
                if received_bytes > max_bytes:
                    await _send_json(send, 413, {"detail": "Request body too large."}, req_id)
                    return
                chunks.append(msg)
                if not msg.get("more_body", False):
                    break

            idx = 0

            async def _replay_receive() -> Message:
                nonlocal idx
                if idx < len(chunks):
                    item = chunks[idx]
                    idx += 1
                    return item
                # Delegate back to the real ASGI receive so Streamable HTTP does not see a fake disconnect.
                return await receive()

            ctx_token = set_active_auth_context(auth_ctx)
            try:
                await self.app(scope, _replay_receive, send)
            finally:
                reset_active_auth_context(ctx_token)
        finally:
            reset_request_id(req_token)


class _ReadOnlyPGState:
    """Lazy lifecycle-managed read-only PostgreSQL pool, SQLValidator, and executor."""

    def __init__(self, settings: PGMCPServerSettings) -> None:
        self.settings = settings
        self._pool: PostgresPoolManager | None = None
        self._validator: SQLValidator | None = None
        self._executor: ReadOnlyPostgresExecutor | None = None

    def get_pool(self) -> PostgresPoolManager:
        if self._pool is None:
            self._pool = PostgresPoolManager(
                readonly=True,
                min_size=self.settings.pool_min_size,
                max_size=self.settings.pool_max_size,
                connect_timeout=self.settings.pool_connect_timeout,
            )
        return self._pool

    def get_validator(self) -> SQLValidator:
        if self._validator is None:
            pg_pool = None
            try:
                pg_pool = self.get_pool()
            except (PostgresConfigError, PostgresConnectionError):
                pg_pool = None
            self._validator = SQLValidator(
                schema_path=self.settings.schema_path,
                pg_pool=pg_pool,
                pg_schema=self.settings.pg_schema,
                max_rows=self.settings.sql_max_rows,
            )
        return self._validator

    def get_executor(self) -> ReadOnlyPostgresExecutor:
        if self._executor is None:
            self._executor = ReadOnlyPostgresExecutor(
                pg_pool=self.get_pool(),
                timeout_seconds=self.settings.sql_timeout_seconds,
                schema_name=self.settings.pg_schema,
            )
        return self._executor

    def ping(self) -> tuple[bool, float, str]:
        t0 = time.monotonic()
        try:
            pool = self.get_pool()
            with pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1 AS ok;")
                    cur.fetchone()
            return True, round((time.monotonic() - t0) * 1000.0, 2), "ok"
        except (PostgresConfigError, PostgresConnectionError) as exc:
            return False, round((time.monotonic() - t0) * 1000.0, 2), type(exc).__name__
        except Exception as exc:
            return False, round((time.monotonic() - t0) * 1000.0, 2), type(exc).__name__

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None
        self._executor = None


_SAFE_PARAM_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")


def _normalize_mcp_sql_parameters(
    parameters: list[Any] | dict[str, Any] | None,
) -> list[Any] | dict[str, Any] | None:
    """Validate positional list or named dict SQL parameters before passing to SQLValidator."""
    if parameters is None:
        return None
    if isinstance(parameters, list):
        return list(parameters)
    if isinstance(parameters, dict):
        cleaned: dict[str, Any] = {}
        for key, value in parameters.items():
            if not isinstance(key, str) or not _SAFE_PARAM_KEY_RE.match(key):
                raise SQLValidationError(f"Invalid named SQL parameter key: {key!r}.")
            cleaned[key] = value
        return cleaned
    raise SQLValidationError("SQL parameters must be a list or dictionary.")


def create_pg_mcp_app(
    settings: PGMCPServerSettings | None = None,
    *,
    sql_validator: SQLValidator | None = None,
    sql_executor: ReadOnlyPostgresExecutor | None = None,
    pg_pool: PostgresPoolManager | None = None,
) -> Starlette:
    """Create the authenticated Streamable HTTP Starlette app for pg_mcp_server.

    Supports injecting validator/executor/pool cleanly in tests without touching production DB.
    """
    resolved = settings or load_pg_mcp_server_settings()
    state = _ReadOnlyPGState(resolved)
    if pg_pool is not None:
        state._pool = pg_pool
    if sql_validator is not None:
        state._validator = sql_validator
    if sql_executor is not None:
        state._executor = sql_executor

    def _effective_ctx() -> VerifiedMCPAuthContext:
        ctx = get_active_auth_context()
        if ctx is not None:
            return ctx
        # Defensive fallback: never widen beyond server ceiling.
        return VerifiedMCPAuthContext(
            allowed_tables=resolved.ceiling_allowed_tables,
            blocked_columns=resolved.ceiling_blocked_columns,
            role_name="default_restricted",
        )

    mcp = MCPServer(
        name="ecommerce-postgresql-mcp-server",
        description=(
            "Read-only, AST-validated, RBAC-scoped PostgreSQL MCP server reusing "
            "SQLValidator and ReadOnlyPostgresExecutor over READONLY_DATABASE_URL."
        ),
    )

    @mcp.tool()
    def execute_validated_select(
        sql: str,
        parameters: list[Any] | dict[str, Any] | None = None,
        explanation: str = "",
    ) -> str:
        """Validate (SQLGlot AST + server-side RBAC) and execute a single read-only PostgreSQL SELECT query.

        Supports both positional list (%s / ?) and named dict (%(name)s / :name) SQL parameters.
        Rejects DDL, DML, multiple statements, system catalogs, internal app/checkpoint tables,
        forbidden functions, unauthorized tables, and blocked columns. Enforces row limits and
        read-only transaction timeouts via READONLY_DATABASE_URL.
        """
        t0 = time.monotonic()
        ctx = _effective_ctx()
        try:
            safe_params = _normalize_mcp_sql_parameters(parameters)
            validator = state.get_validator()
            validated = validator.validate(
                sql=sql,
                parameters=safe_params,
                allowed_tables=ctx.allowed_tables,
                blocked_columns=ctx.blocked_columns,
                role_name=ctx.role_name,
            )
        except SQLValidationError as exc:
            ms = round((time.monotonic() - t0) * 1000.0, 2)
            log_event(
                logger,
                logging.WARNING,
                "pg_mcp.sql_validation_rejected",
                role=ctx.role_name,
                duration_ms=ms,
                reason=str(exc)[:180],
            )
            return json.dumps(
                {
                    "success": False,
                    "error_type": "validation_error",
                    "error": str(exc),
                    "sql": "",
                    "columns": [],
                    "rows": [],
                    "row_count": 0,
                    "duration_ms": ms,
                    "truncated": False,
                },
                ensure_ascii=False,
            )

        try:
            executor = state.get_executor()
            exec_res = executor.execute(validated)
        except (PostgresConfigError, PostgresConnectionError) as exc:
            ms = round((time.monotonic() - t0) * 1000.0, 2)
            log_event(
                logger,
                logging.ERROR,
                "pg_mcp.db_unavailable",
                error=type(exc).__name__,
                duration_ms=ms,
            )
            return json.dumps(
                {
                    "success": False,
                    "error_type": "connection_error",
                    "error": f"Read-only PostgreSQL unavailable ({type(exc).__name__}).",
                    "sql": validated.validated_sql,
                    "columns": [],
                    "rows": [],
                    "row_count": 0,
                    "duration_ms": ms,
                    "truncated": False,
                },
                ensure_ascii=False,
            )

        payload = exec_res.to_dict()
        payload["error_type"] = None if exec_res.success else "execution_error"
        log_event(
            logger,
            logging.INFO if exec_res.success else logging.WARNING,
            "pg_mcp.sql_executed",
            role=ctx.role_name,
            success=exec_res.success,
            row_count=exec_res.row_count,
            tables=sorted(validated.referenced_tables),
            duration_ms=round(exec_res.duration_ms, 2),
            truncated=exec_res.truncated,
            purpose=(explanation or "")[:80],
        )
        return json.dumps(payload, default=str, ensure_ascii=False)

    @mcp.tool()
    def describe_authorized_tables() -> str:
        """List only database tables and columns authorized for the caller's verified RBAC context."""
        ctx = _effective_ctx()
        validator = state.get_validator()
        table_cols_map = getattr(validator, "table_columns", {}) or {}
        blocked_l = {c.lower() for c in ctx.blocked_columns}
        allowed_l = {t.lower() for t in ctx.allowed_tables}
        tables_out: list[dict[str, Any]] = []
        for t_name in sorted(table_cols_map.keys()):
            if t_name.lower() not in allowed_l:
                continue
            cols = [
                c
                for c in sorted(table_cols_map.get(t_name, ()))
                if f"{t_name.lower()}.{c.lower()}" not in blocked_l
            ]
            tables_out.append({"table_name": t_name, "columns": cols})
        log_event(
            logger,
            logging.INFO,
            "pg_mcp.describe_tables",
            role=ctx.role_name,
            table_count=len(tables_out),
        )
        return json.dumps({"tables": tables_out, "table_count": len(tables_out)}, ensure_ascii=False)

    @mcp.tool()
    def pg_health_check() -> str:
        """Run a lightweight read-only SELECT 1 connectivity check against PostgreSQL."""
        ok, ms, detail = state.ping()
        return json.dumps(
            {"status": "ok" if ok else "error", "duration_ms": ms, "detail": detail},
            ensure_ascii=False,
        )

    transport_security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=list(resolved.allowed_hosts),
        allowed_origins=list(resolved.allowed_origins),
        validate_host=True,
        validate_origin=True,
    )

    mcp_sub_app = mcp.streamable_http_app(
        streamable_http_path=resolved.mcp_path,
        stateless_http=True,
        max_request_body_size=resolved.max_request_body_bytes,
        transport_security=transport_security,
        host=resolved.host,
    )

    async def healthz(request: Request) -> JSONResponse:
        db_ok, db_ms, db_detail = state.ping()
        overall = "healthy" if (resolved.auth_configured and db_ok) else "degraded"
        return JSONResponse(
            {
                "status": overall,
                "service": "pg_mcp_server",
                "auth_configured": resolved.auth_configured,
                "postgresql": {"status": "ok" if db_ok else "error", "duration_ms": db_ms, "detail": db_detail},
            },
            status_code=200 if overall == "healthy" else 503,
        )

    @contextlib.asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        async with mcp_sub_app.router.lifespan_context(mcp_sub_app):
            log_event(
                logger,
                logging.INFO,
                "pg_mcp.started",
                host=resolved.host,
                port=resolved.port,
                path=resolved.mcp_path,
                auth_configured=resolved.auth_configured,
                pool_max=resolved.pool_max_size,
                ceiling_table_count=len(resolved.ceiling_allowed_tables),
            )
            try:
                yield
            finally:
                if pg_pool is None:
                    state.close()
                log_event(logger, logging.INFO, "pg_mcp.stopped")

    inner = Starlette(
        routes=[
            Route("/healthz", healthz, methods=["GET"]),
            Mount("/", app=mcp_sub_app),
        ],
        lifespan=lifespan,
    )
    # Apply pure ASGI service-auth + signed RBAC + body limit + structured logging middleware.
    # Keep Starlette outer return type compatible with uvicorn/TestClient.
    inner.add_middleware(_PGMCPAuthMiddleware, settings=resolved)
    return inner


def _build_default_app() -> Starlette:
    return create_pg_mcp_app()


app = _build_default_app()


def main() -> None:
    cfg = load_pg_mcp_server_settings()
    uvicorn.run(
        "pg_mcp_server.server:app",
        host=cfg.host,
        port=cfg.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
