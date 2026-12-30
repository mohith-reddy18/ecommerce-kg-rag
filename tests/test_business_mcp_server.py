"""Comprehensive Phase 3 tests: Unauthenticated Business Tools MCP Server (Streamable HTTP)."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from typing import Any

import httpx2
import pytest
import uvicorn
from mcp import Client

from business_mcp_server.config import (
    APPROVED_BUSINESS_MCP_TOOLS,
    DEFAULT_ALLOWED_TABLES,
    BusinessMCPServerSettings,
)
from business_mcp_server.server import create_business_mcp_app
from business_mcp_server.tool_adapters import invoke_existing_business_tool
from sql_guard.executor import SQLExecutionResult
from sql_guard.validator import SQLValidator, ValidatedSQL


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _FakePool:
    class _Cur:
        def __enter__(self) -> "_FakePool._Cur":
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def execute(self, _sql: str) -> None:
            return None

        def fetchone(self) -> dict[str, int]:
            return {"ok": 1}

    class _Conn:
        def __enter__(self) -> "_FakePool._Conn":
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def cursor(self) -> "_FakePool._Cur":
            return _FakePool._Cur()

    def connection(self) -> "_FakePool._Conn":
        return _FakePool._Conn()

    def close(self) -> None:
        return None


class _FakeExecutor:
    def __init__(self, *, fail_with: str | None = None) -> None:
        self.calls: list[ValidatedSQL] = []
        self._fail_with = fail_with

    def execute(self, validated: ValidatedSQL) -> SQLExecutionResult:
        self.calls.append(validated)
        if self._fail_with:
            return SQLExecutionResult(
                success=False,
                sql=validated.validated_sql,
                duration_ms=2.0,
                error=self._fail_with,
            )
        return SQLExecutionResult(
            success=True,
            sql=validated.validated_sql,
            columns=["id", "name"],
            rows=[{"id": 1, "name": "Sample Row"}],
            row_count=1,
            duration_ms=2.5,
            truncated=False,
        )

    def close(self) -> None:
        return None


class _LiveBusinessMCP:
    def __init__(
        self,
        *,
        fail_with: str | None = None,
        allowed_tables: frozenset[str] | None = None,
        max_body_bytes: int = 262144,
    ) -> None:
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        self.health_url = f"http://127.0.0.1:{self.port}/healthz"
        self.executor = _FakeExecutor(fail_with=fail_with)
        self.validator = SQLValidator(validate_via_db=False)
        self.settings = BusinessMCPServerSettings(
            host="127.0.0.1",
            port=self.port,
            mcp_path="/mcp",
            allowed_hosts=("127.0.0.1:*", "localhost:*"),
            allowed_origins=("https://claude.ai", "http://127.0.0.1:*", "http://localhost:*"),
            allowed_tables=allowed_tables if allowed_tables is not None else DEFAULT_ALLOWED_TABLES,
            max_request_body_bytes=max_body_bytes,
        )
        self.app = create_business_mcp_app(
            settings=self.settings,
            sql_validator=self.validator,
            sql_executor=self.executor,  # type: ignore[arg-type]
            pg_pool=_FakePool(),  # type: ignore[arg-type]
        )
        self._server = uvicorn.Server(
            uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="error")
        )
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def __enter__(self) -> "_LiveBusinessMCP":
        self._thread.start()
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if self._server.started:
                break
            time.sleep(0.05)
        assert self._server.started, "business_mcp_server failed to start"
        return self

    def __exit__(self, *_: Any) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5.0)


async def _list_and_call(
    url: str, calls: list[tuple[str, dict[str, Any]]]
) -> tuple[list[Any], list[dict[str, Any]]]:
    # Connects with NO token / NO auth headers.
    async with Client(url, read_timeout_seconds=8.0) as client:
        listed = await client.list_tools()
        tools = list(getattr(listed, "tools", None) or [])
        outputs: list[dict[str, Any]] = []
        for name, args in calls:
            res = await client.call_tool(name, args)
            text = "".join(
                str(getattr(item, "text", ""))
                for item in (getattr(res, "content", None) or [])
            )
            outputs.append(json.loads(text) if text else {"is_error": getattr(res, "is_error", False)})
        return tools, outputs


def test_health_and_no_oauth_routes_exposed() -> None:
    with _LiveBusinessMCP() as srv:
        r_health = httpx2.get(srv.health_url, timeout=3.0)
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["status"] == "healthy"
        assert body["authentication"] == "none"
        assert body["postgresql"]["status"] == "ok"

        # OAuth discovery route is removed.
        r_prm = httpx2.get(
            f"http://127.0.0.1:{srv.port}/.well-known/oauth-protected-resource/mcp",
            timeout=3.0,
        )
        assert r_prm.status_code == 404


def test_unauthenticated_discovery_exact_five_tools_and_execution() -> None:
    with _LiveBusinessMCP() as srv:
        calls = [
            ("browse_active_catalog", {"category_name": "Audio", "max_price": 500, "active_only": True, "limit": 10}),
            ("analyze_product_performance", {"sort_by": "units_sold", "limit": 5}),
            ("rollup_category_hierarchy", {"include_empty": True}),
            ("summarize_product_reviews", {"product_name": "Headphones", "limit": 5}),
            ("list_active_offers", {"active_only": True}),
        ]
        tools, outputs = asyncio.run(_list_and_call(srv.url, calls))

        discovered_names = [t.name for t in tools]
        assert set(discovered_names) == set(APPROVED_BUSINESS_MCP_TOOLS)
        assert len(discovered_names) == 5
        for tool in tools:
            schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None) or {}
            props = schema.get("properties", {})
            assert "persona" not in props
            assert "allowed_tables" not in props
            assert "blocked_columns" not in props

        assert len(outputs) == 5
        assert len(srv.executor.calls) == 5
        for (expected_name, _), out in zip(calls, outputs):
            assert out["status"] == "ok", f"{expected_name} failed: {out}"
            assert out["tool"] == expected_name
            assert out["row_count"] == 1


def test_host_security_and_body_size_guard_retained() -> None:
    with _LiveBusinessMCP(max_body_bytes=2048) as srv:
        # Invalid Host header still blocked by DNS-rebinding protection (421).
        r_host = httpx2.post(
            srv.url,
            json={},
            headers={"Host": "evil.attacker.internal"},
            timeout=3.0,
        )
        assert r_host.status_code == 421

        # Oversized body still rejected (413).
        r_big = httpx2.post(srv.url, content=b"x" * 4096, timeout=3.0)
        assert r_big.status_code == 413


def test_table_restrictions_prevent_unauthorized_table_access() -> None:
    # Restricting server config to public catalog tables blocks order_items-backed tools cleanly.
    with _LiveBusinessMCP(allowed_tables=frozenset({"categories", "products", "reviews", "coupons"})) as srv:
        calls = [
            ("browse_active_catalog", {"limit": 5}),
            ("analyze_product_performance", {"sort_by": "revenue", "limit": 5}),
            ("rollup_category_hierarchy", {"include_empty": True}),
        ]
        _, outputs = asyncio.run(_list_and_call(srv.url, calls))
        by_tool = {o["tool"]: o for o in outputs}

        assert by_tool["browse_active_catalog"]["status"] == "ok"
        assert by_tool["analyze_product_performance"]["status"] == "error"
        assert by_tool["analyze_product_performance"]["error_code"] == "forbidden"
        assert by_tool["rollup_category_hierarchy"]["status"] == "error"
        assert by_tool["rollup_category_hierarchy"]["error_code"] == "forbidden"
        assert len(srv.executor.calls) == 1


def test_unapproved_tools_input_validation_and_sanitized_db_errors() -> None:
    settings = BusinessMCPServerSettings()
    unapproved_raw = invoke_existing_business_tool(
        tool_name="run_validated_sql_query",
        arguments={"sql": "SELECT 1"},
        settings=settings,
        sql_validator=SQLValidator(validate_via_db=False),
        sql_executor=_FakeExecutor(),  # type: ignore[arg-type]
    )
    assert json.loads(unapproved_raw)["error_code"] == "tool_not_allowed"

    # Database errors remain sanitized.
    with _LiveBusinessMCP(fail_with="FATAL: password authentication failed for postgresql://secret:pw@host/db") as srv_err:
        _, outputs = asyncio.run(_list_and_call(srv_err.url, [("browse_active_catalog", {"limit": 5})]))
        err_out = outputs[0]
        assert err_out["status"] == "error"
        assert err_out["error_code"] == "service_unavailable"
        raw_json = json.dumps(err_out).lower()
        assert "password" not in raw_json
        assert "postgresql://" not in raw_json
        assert "secret" not in raw_json

    # Invalid arguments fail cleanly without hitting DB.
    with _LiveBusinessMCP() as srv:
        async def _call_bad() -> list[bool]:
            flags: list[bool] = []
            async with Client(srv.url, read_timeout_seconds=8.0) as client:
                for name, args in [
                    ("browse_active_catalog", {"max_price": -10}),
                    ("browse_active_catalog", {"limit": 500}),
                    ("analyze_product_performance", {"sort_by": "DROP TABLE"}),
                ]:
                    res = await client.call_tool(name, args)
                    text = "".join(str(getattr(i, "text", "")) for i in (getattr(res, "content", None) or []))
                    is_err = bool(getattr(res, "is_error", False))
                    if not is_err and text:
                        try:
                            is_err = json.loads(text).get("status") == "error"
                        except ValueError:
                            is_err = True
                    flags.append(is_err)
            return flags

        assert all(asyncio.run(_call_bad()))
        assert len(srv.executor.calls) == 0


def test_no_oauth_or_ml_or_pdf_modules_loaded() -> None:
    import subprocess
    import sys

    code = (
        "import sys; from business_mcp_server.server import app; "
        "forbidden = [m for m in ("
        "'business_mcp_server.auth', 'jwt', 'torch', 'sentence_transformers', "
        "'onnxruntime', 'chromadb', 'fitz', 'pymupdf', 'pytesseract', 'google.genai'"
        ") if m in sys.modules]; "
        "assert not forbidden, f'Unexpected modules loaded: {forbidden}'; "
        "print('CLEAN_PROCESS_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr} stdout={proc.stdout}"
    assert "CLEAN_PROCESS_OK" in proc.stdout
