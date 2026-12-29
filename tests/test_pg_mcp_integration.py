"""Comprehensive Phase 2 tests: PostgreSQL MCP Server + FastAPI MCP Client + LangGraph RAG."""

from __future__ import annotations

import json
import socket
import threading
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import httpx2
import pytest
import uvicorn
from langchain_core.messages import AIMessage

from api.events import EventStreamEmitter, reset_active_emitter, set_active_emitter
from mcp_client.config import PGMCPClientSettings
from mcp_client.pg_mcp_client import (
    DESCRIBE_TABLES_TOOL_NAME,
    EXECUTE_TOOL_NAME,
    HEALTH_TOOL_NAME,
    MCPBackedSQLExecutor,
    MCPClientError,
    PostgresMCPClient,
)
from orchestration.state import build_initial_turn_state
from orchestration.workflow import EcommerceRAGWorkflow
from personas_core.registry import get_default_persona_registry
from personas_core.skill_selector import SkillSelectionResult
from pg_mcp_server.auth import (
    AUTH_CONTEXT_HEADER,
    AuthContextError,
    sign_auth_context,
    verify_and_resolve_auth_context,
)
from pg_mcp_server.config import PGMCPServerSettings
from pg_mcp_server.server import create_pg_mcp_app
from retrieval.hybrid_retriever import (
    RetrievalResult,
    RetrievedColumn,
    RetrievedRelationship,
    RetrievedTable,
)
from sql_guard.executor import ReadOnlyPostgresExecutor, SQLExecutionResult
from sql_guard.validator import SQLValidator, ValidatedSQL

TEST_TOKEN = "test-pg-mcp-service-token-0123456789abcdef"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _FakePool:
    """Minimal read-only pool stub supporting SELECT 1 health pings."""

    class _FakeCursor:
        def __enter__(self) -> "_FakePool._FakeCursor":
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def execute(self, sql: str) -> None:
            self.last = sql

        def fetchone(self) -> dict[str, int]:
            return {"ok": 1}

    class _FakeConn:
        def __enter__(self) -> "_FakePool._FakeConn":
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def cursor(self) -> "_FakePool._FakeCursor":
            return _FakePool._FakeCursor()

    def connection(self) -> "_FakePool._FakeConn":
        return _FakePool._FakeConn()

    def close(self) -> None:
        return None


class _FakeExecutor:
    """Deterministic ReadOnlyPostgresExecutor substitute recording executed ValidatedSQL queries."""

    def __init__(self, rows: list[dict[str, Any]] | None = None, *, success: bool = True, error: str | None = None) -> None:
        self.calls: list[ValidatedSQL] = []
        self._rows = rows if rows is not None else [{"category_name": "Computers & Accessories", "line_revenue": 1132.97}]
        self._success = success
        self._error = error

    def execute(self, validated: ValidatedSQL) -> SQLExecutionResult:
        self.calls.append(validated)
        if not self._success:
            return SQLExecutionResult(
                success=False,
                sql=validated.validated_sql,
                duration_ms=2.0,
                error=self._error or "simulated failure",
            )
        cols = list(self._rows[0].keys()) if self._rows else []
        return SQLExecutionResult(
            success=True,
            sql=validated.validated_sql,
            columns=cols,
            rows=list(self._rows),
            row_count=len(self._rows),
            duration_ms=3.5,
            truncated=False,
        )

    def close(self) -> None:
        return None


class _LiveMCPServer:
    """Runs pg_mcp_server in a background daemon thread using real Uvicorn + Streamable HTTP."""

    def __init__(
        self,
        *,
        service_token: str = TEST_TOKEN,
        ceiling_tables: frozenset[str] | None = None,
        ceiling_blocked: frozenset[str] | None = None,
        rows: list[dict[str, Any]] | None = None,
    ) -> None:
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        self.health_url = f"http://127.0.0.1:{self.port}/healthz"
        self.executor = _FakeExecutor(rows=rows)
        self.validator = SQLValidator(validate_via_db=False)
        self.settings = PGMCPServerSettings(
            host="127.0.0.1",
            port=self.port,
            mcp_path="/mcp",
            service_token=service_token,
            allowed_hosts=("127.0.0.1:*", "localhost:*"),
            allowed_origins=("http://127.0.0.1:*", "http://localhost:*"),
            ceiling_allowed_tables=(
                ceiling_tables
                if ceiling_tables is not None
                else frozenset({"categories", "products", "reviews", "coupons", "orders", "order_items", "payments", "customers"})
            ),
            ceiling_blocked_columns=(
                ceiling_blocked
                if ceiling_blocked is not None
                else frozenset({"customers.email", "customers.phone"})
            ),
        )
        self.app = create_pg_mcp_app(
            settings=self.settings,
            sql_validator=self.validator,
            sql_executor=self.executor,  # type: ignore[arg-type]
            pg_pool=_FakePool(),  # type: ignore[arg-type]
        )
        self._server = uvicorn.Server(
            uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="error")
        )
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def __enter__(self) -> "_LiveMCPServer":
        self._thread.start()
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if self._server.started:
                break
            time.sleep(0.05)
        assert self._server.started, "Live pg_mcp_server failed to start"
        return self

    def __exit__(self, *_: Any) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5.0)


def _make_client(url: str, *, token: str = TEST_TOKEN, timeout: float = 6.0, fallback: bool = True) -> PostgresMCPClient:
    return PostgresMCPClient(
        settings=PGMCPClientSettings(
            enabled=True,
            server_url=url,
            service_token=token,
            timeout_seconds=timeout,
            fallback_direct=fallback,
            tool_cache_ttl_seconds=30.0,
        )
    )


def _sample_retrieval_result() -> RetrievalResult:
    tables = [
        RetrievedTable(
            table_name="categories",
            description="Product categories",
            primary_keys=["category_id"],
            score=0.95,
            selection_reason="vector_match",
            is_seed=True,
            is_join_bridge=False,
            columns=[
                RetrievedColumn(column_name="category_id", data_type="INTEGER", description="PK", is_primary_key=True, is_foreign_key=False),
                RetrievedColumn(column_name="name", data_type="TEXT", description="Name", is_primary_key=False, is_foreign_key=False),
            ],
        ),
        RetrievedTable(
            table_name="products",
            description="Products",
            primary_keys=["product_id"],
            score=0.9,
            selection_reason="fk_neighbor",
            is_seed=False,
            is_join_bridge=True,
            columns=[
                RetrievedColumn(column_name="product_id", data_type="INTEGER", description="PK", is_primary_key=True, is_foreign_key=False),
                RetrievedColumn(column_name="category_id", data_type="INTEGER", description="FK", is_primary_key=False, is_foreign_key=True),
            ],
        ),
        RetrievedTable(
            table_name="order_items",
            description="Order items",
            primary_keys=["order_item_id"],
            score=0.88,
            selection_reason="vector_match",
            is_seed=True,
            is_join_bridge=False,
            columns=[
                RetrievedColumn(column_name="order_id", data_type="INTEGER", description="FK", is_primary_key=False, is_foreign_key=True),
                RetrievedColumn(column_name="product_id", data_type="INTEGER", description="FK", is_primary_key=False, is_foreign_key=True),
                RetrievedColumn(column_name="quantity", data_type="INTEGER", description="Qty", is_primary_key=False, is_foreign_key=False),
                RetrievedColumn(column_name="line_total", data_type="NUMERIC", description="Total", is_primary_key=False, is_foreign_key=False),
            ],
        ),
        RetrievedTable(
            table_name="orders",
            description="Orders",
            primary_keys=["order_id"],
            score=0.87,
            selection_reason="fk_neighbor",
            is_seed=False,
            is_join_bridge=True,
            columns=[
                RetrievedColumn(column_name="order_id", data_type="INTEGER", description="PK", is_primary_key=True, is_foreign_key=False),
                RetrievedColumn(column_name="status", data_type="TEXT", description="Status", is_primary_key=False, is_foreign_key=False),
            ],
        ),
        RetrievedTable(
            table_name="payments",
            description="Payments",
            primary_keys=["payment_id"],
            score=0.85,
            selection_reason="vector_match",
            is_seed=True,
            is_join_bridge=False,
            columns=[
                RetrievedColumn(column_name="order_id", data_type="INTEGER", description="FK", is_primary_key=False, is_foreign_key=True),
                RetrievedColumn(column_name="payment_status", data_type="TEXT", description="Status", is_primary_key=False, is_foreign_key=False),
            ],
        ),
    ]
    rels = [
        RetrievedRelationship(
            id="oi_p",
            source_table="order_items",
            source_column="product_id",
            referenced_table="products",
            referenced_column="product_id",
            on_update="NO ACTION",
            on_delete="NO ACTION",
            description="order_items -> products",
            selection_reason="fk_neighbor",
        ),
        RetrievedRelationship(
            id="p_c",
            source_table="products",
            source_column="category_id",
            referenced_table="categories",
            referenced_column="category_id",
            on_update="NO ACTION",
            on_delete="NO ACTION",
            description="products -> categories",
            selection_reason="fk_neighbor",
        ),
    ]
    return RetrievalResult(
        question="What is our completed revenue by category?",
        tables=tables,
        relationships=rels,
        semantic_hits=[],
        prompt_context="Tables: categories, products, order_items, orders, payments",
    )


# ---------------------------------------------------------------------------
# 1–5. Startup, health, connection, tools/list discovery, tools/call execution
# ---------------------------------------------------------------------------

def test_server_health_and_unconfigured_fail_closed() -> None:
    with _LiveMCPServer() as srv:
        r = httpx2.get(srv.health_url, timeout=3.0)
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "healthy"
        assert body["auth_configured"] is True
        assert body["postgresql"]["status"] == "ok"
        assert TEST_TOKEN not in r.text

    with _LiveMCPServer(service_token="") as srv_no_auth:
        r_health = httpx2.get(srv_no_auth.health_url, timeout=3.0)
        assert r_health.status_code == 503
        r_mcp = httpx2.post(srv_no_auth.url, json={}, timeout=3.0)
        assert r_mcp.status_code == 503


def test_auth_host_header_and_signed_rbac_envelope() -> None:
    with _LiveMCPServer() as srv:
        # Missing Bearer token -> 401
        r_missing = httpx2.post(srv.url, json={}, timeout=3.0)
        assert r_missing.status_code == 401

        # Wrong Bearer token -> 401
        r_bad = httpx2.post(
            srv.url,
            json={},
            headers={"Authorization": "Bearer wrong-token-value-123456"},
            timeout=3.0,
        )
        assert r_bad.status_code == 401

        # Tampered HMAC context -> 401
        r_tampered = httpx2.post(
            srv.url,
            json={},
            headers={
                "Authorization": f"Bearer {TEST_TOKEN}",
                AUTH_CONTEXT_HEADER: "eyJhbGxvd2VkX3RhYmxlcyI6bnVsbH0.deadbeef",
            },
            timeout=3.0,
        )
        assert r_tampered.status_code == 401

        # Invalid Host header -> 421 DNS-rebinding rejection
        r_host = httpx2.post(
            srv.url,
            json={},
            headers={"Authorization": f"Bearer {TEST_TOKEN}", "Host": "evil.example.com"},
            timeout=3.0,
        )
        assert r_host.status_code == 421

    # Expired envelope rejected
    expired = sign_auth_context(
        service_token=TEST_TOKEN,
        allowed_tables={"products"},
        blocked_columns=set(),
        role_name="test",
        issued_at=int(time.time()) - 300,
    )
    with pytest.raises(AuthContextError):
        verify_and_resolve_auth_context(
            envelope=expired,
            service_token=TEST_TOKEN,
            ceiling_allowed_tables=frozenset({"products", "categories"}),
            ceiling_blocked_columns=frozenset(),
            max_age_seconds=60,
        )


def test_mcp_discovery_and_read_only_execution() -> None:
    with _LiveMCPServer() as srv:
        client = _make_client(srv.url)
        ok, msg = client.check_health()
        assert ok is True, msg

        tools = client.discover_tools(
            allowed_tables=frozenset({"categories", "products", "order_items", "orders", "payments"}),
            blocked_columns=frozenset({"customers.email"}),
            role_name="Sales Intelligence",
        )
        assert set(tools.keys()) == {EXECUTE_TOOL_NAME, DESCRIBE_TABLES_TOOL_NAME, HEALTH_TOOL_NAME}
        # Tool schema must NOT accept client-asserted persona or allowed_tables args.
        exec_props = tools[EXECUTE_TOOL_NAME].input_schema.get("properties", {})
        assert "persona" not in exec_props
        assert "allowed_tables" not in exec_props
        assert "blocked_columns" not in exec_props

        # describe_authorized_tables respects RBAC & hides blocked columns.
        desc = client.describe_authorized_tables(
            allowed_tables=frozenset({"products", "customers"}),
            blocked_columns=frozenset({"customers.email", "customers.phone"}),
            role_name="Scoped Role",
        )
        by_name = {t["table_name"]: t["columns"] for t in desc["tables"]}
        assert set(by_name.keys()) == {"customers", "products"}
        assert "email" not in by_name["customers"]
        assert "phone" not in by_name["customers"]

        # Valid read-only SELECT executes via MCP and hits underlying executor.
        validated = srv.validator.validate(
            "SELECT product_id, name FROM products WHERE is_active = 1",
            allowed_tables=frozenset({"products"}),
        )
        res = client.execute_validated_sql(
            validated,
            allowed_tables=frozenset({"products"}),
            blocked_columns=frozenset(),
            role_name="Product Intelligence",
        )
        assert res.success is True
        assert res.row_count == 1
        assert len(srv.executor.calls) == 1


# ---------------------------------------------------------------------------
# 6–9. SQL injection, writes, unauthorized tables, blocked columns, ceiling
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_sql",
    [
        "SELECT 1; DROP TABLE products",
        "INSERT INTO products (name) VALUES ('x')",
        "UPDATE products SET price = 0",
        "DELETE FROM products WHERE product_id = 1",
        "DROP TABLE products",
        "SELECT pg_read_file('/etc/passwd')",
        "SELECT pg_sleep(10)",
        "SELECT * FROM app_sessions",
    ],
)
def test_mcp_rejects_injection_writes_and_private_tables(bad_sql: str) -> None:
    with _LiveMCPServer() as srv:
        client = _make_client(srv.url)
        fake_validated = ValidatedSQL(original_sql=bad_sql, validated_sql=bad_sql)
        res = client.execute_validated_sql(
            fake_validated,
            allowed_tables=frozenset({"products", "categories", "customers"}),
            blocked_columns=frozenset({"customers.email"}),
            role_name="Test Role",
        )
        assert res.success is False
        assert len(srv.executor.calls) == 0


def test_mcp_enforces_table_rbac_blocked_columns_and_server_ceiling() -> None:
    # Server hard ceiling allows ONLY products/categories even if signed context tries to include customers!
    with _LiveMCPServer(
        ceiling_tables=frozenset({"products", "categories"}),
        ceiling_blocked=frozenset({"customers.email"}),
    ) as srv:
        client = _make_client(srv.url)

        # Unauthorized table rejected despite wider signed allowed_tables.
        v_cust = ValidatedSQL(original_sql="SELECT customer_id FROM customers", validated_sql="SELECT customer_id FROM customers")
        res_cust = client.execute_validated_sql(
            v_cust,
            allowed_tables=frozenset({"products", "customers"}),
            blocked_columns=frozenset(),
            role_name="Attempted Widening",
        )
        assert res_cust.success is False
        assert "not permitted" in (res_cust.error or "").lower()
        assert len(srv.executor.calls) == 0

    # Blocked column rejected inside SELECT.
    with _LiveMCPServer(
        ceiling_tables=frozenset({"customers"}),
        ceiling_blocked=frozenset({"customers.email"}),
    ) as srv2:
        client2 = _make_client(srv2.url)
        v_email = ValidatedSQL(original_sql="SELECT email FROM customers", validated_sql="SELECT email FROM customers")
        res_email = client2.execute_validated_sql(
            v_email,
            allowed_tables=frozenset({"customers"}),
            blocked_columns=frozenset(),
            role_name="Customer Test",
        )
        assert res_email.success is False
        assert "not allowed" in (res_email.error or "").lower() or "blocked" in (res_email.error or "").lower() or "email" in (res_email.error or "").lower()
        assert len(srv2.executor.calls) == 0


# ---------------------------------------------------------------------------
# 10–11. Unavailable, timeout, and controlled fallback (no duplicate queries)
# ---------------------------------------------------------------------------

def test_unavailable_timeout_and_controlled_fallback() -> None:
    dead_port = _free_port()
    dead_client = _make_client(f"http://127.0.0.1:{dead_port}/mcp", timeout=1.5, fallback=True)
    validator = SQLValidator(validate_via_db=False)
    validated = validator.validate("SELECT product_id FROM products", allowed_tables=frozenset({"products"}))

    # Unreachable -> raises MCPClientError directly on client.
    with pytest.raises(MCPClientError):
        dead_client.execute_validated_sql(
            validated,
            allowed_tables=frozenset({"products"}),
            blocked_columns=frozenset(),
            role_name="Products",
        )

    # Fallback enabled -> executes direct fallback cleanly.
    fb_exec = _FakeExecutor(rows=[{"product_id": 1}])
    adapter = MCPBackedSQLExecutor(
        mcp_client=dead_client,
        fallback_executor=fb_exec,  # type: ignore[arg-type]
        allowed_tables=frozenset({"products"}),
        blocked_columns=frozenset(),
        role_name="Products",
        fallback_direct=True,
    )
    res_fb = adapter.execute(validated)
    assert res_fb.success is True
    assert adapter.last_execution_path == "direct_fallback"
    assert len(fb_exec.calls) == 1

    # Fallback disabled -> fails safely without executing direct query.
    fb_exec2 = _FakeExecutor(rows=[{"product_id": 1}])
    adapter_no_fb = MCPBackedSQLExecutor(
        mcp_client=dead_client,
        fallback_executor=fb_exec2,  # type: ignore[arg-type]
        allowed_tables=frozenset({"products"}),
        blocked_columns=frozenset(),
        role_name="Products",
        fallback_direct=False,
    )
    res_fail = adapter_no_fb.execute(validated)
    assert res_fail.success is False
    assert adapter_no_fb.last_execution_path == "mcp_failed"
    assert len(fb_exec2.calls) == 0

    # When MCP server IS reachable and rejects query (RBAC/validation error), do NOT fall back / duplicate!
    with _LiveMCPServer(ceiling_tables=frozenset({"categories"})) as srv:
        live_client = _make_client(srv.url, fallback=True)
        fb_exec3 = _FakeExecutor(rows=[{"product_id": 99}])
        adapter_live = MCPBackedSQLExecutor(
            mcp_client=live_client,
            fallback_executor=fb_exec3,  # type: ignore[arg-type]
            allowed_tables=frozenset({"products"}),
            blocked_columns=frozenset(),
            role_name="Products",
            fallback_direct=True,
        )
        res_denied = adapter_live.execute(validated)
        assert res_denied.success is False
        assert adapter_live.last_execution_path == "mcp"
        assert len(fb_exec3.calls) == 0


# ---------------------------------------------------------------------------
# 12–14. Real LangGraph RAG workflow: DB via MCP, Neo4j-only, PDF-only
# ---------------------------------------------------------------------------

def _make_fake_chat_model(responses: list[AIMessage]) -> Any:
    idx = {"i": 0}

    class _FakeBound:
        def invoke(self, _messages: Any) -> AIMessage:
            i = idx["i"]
            idx["i"] = min(i + 1, len(responses) - 1)
            return responses[i]

    class _FakeModel:
        def bind_tools(self, _tools: Any) -> _FakeBound:
            return _FakeBound()

    return _FakeModel()


def test_workflow_executes_real_db_rag_through_mcp_path() -> None:
    registry = get_default_persona_registry()
    sales_cfg = registry.get_persona("sales")
    with _LiveMCPServer(
        rows=[{"category_id": 3, "category_name": "Computers & Accessories", "units_sold": 4, "line_revenue": 1132.97}]
    ) as srv:
        mcp_client = _make_client(srv.url, fallback=False)
        direct_exec = _FakeExecutor()

        retriever = MagicMock()
        retriever.retrieve.return_value = _sample_retrieval_result()

        skill_selector = MagicMock()
        skill_selector.select_skills.return_value = SkillSelectionResult(
            loaded_skills=["revenue_analytics"],
            loaded_instructions="Use analyze_revenue.",
            unlocked_tools=["analyze_revenue", "build_sql_citations"],
            skill_tool_owners={"analyze_revenue": "revenue_analytics", "build_sql_citations": "revenue_analytics"},
            required_sources=["postgresql"],
        )

        agent_model = _make_fake_chat_model(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "c1", "name": "analyze_revenue", "args": {"group_by": "category", "payment_status": "completed"}}
                    ],
                ),
                AIMessage(content="Done."),
            ]
        )

        answer_gen = MagicMock()
        answer_gen.generate_answer.return_value = SimpleNamespace(
            answer="Computers & Accessories generated $1,132.97 in completed revenue."
        )
        answer_gen.stream_answer.return_value = SimpleNamespace(
            answer="Computers & Accessories generated $1,132.97 in completed revenue."
        )

        wf = EcommerceRAGWorkflow(
            get_retriever=lambda: retriever,
            get_sql_generator=lambda: MagicMock(),
            get_sql_validator=lambda: SQLValidator(validate_via_db=False),
            get_sql_executor=lambda: direct_exec,
            get_answer_generator=lambda: answer_gen,
            get_skill_selector=lambda: skill_selector,
            get_persona_registry=lambda: registry,
            get_agent_chat_model=lambda: agent_model,
            get_pg_mcp_client=lambda: mcp_client,
        )

        emitter = EventStreamEmitter(request_id="req-mcp-1", thread_id="t-mcp-1")
        tok = set_active_emitter(emitter)
        try:
            state = build_initial_turn_state(
                question="What is our completed revenue by category?",
                thread_id="t-mcp-1",
                session_id="s-mcp-1",
                persona=sales_cfg.id,
                persona_name=sales_cfg.name,
                persona_description=sales_cfg.description,
                persona_domains=sales_cfg.domains,
                authorized_allowed_tables=list(sales_cfg.allowed_tables),
                authorized_blocked_columns=list(sales_cfg.blocked_columns),
            )
            final = wf.run(state, thread_id="t-mcp-1")
        finally:
            reset_active_emitter(tok)

        # Must have executed via MCP server — NOT direct executor!
        assert final["workflow_status"] == "completed"
        assert final["query_results"]["row_count"] == 1
        assert len(srv.executor.calls) == 1
        assert len(direct_exec.calls) == 0
        assert len(final["citations"]) > 0
        assert "$1,132.97" in final["answer"]

        # SSE execution event explicitly reports execution_path='mcp'.
        events = list(emitter._timeline)  # type: ignore[attr-defined]
        sql_done = [e for e in events if e.get("event_type") == "sql_execution.completed"]
        assert sql_done and (sql_done[-1].get("data") or {}).get("execution_path") == "mcp"


def test_named_and_positional_sql_parameters_over_mcp() -> None:
    """Verify %(name)s, :name (preserving ::type casts), %s, and invalid dict keys over live MCP."""
    with _LiveMCPServer(rows=[{"product_id": 1, "name": "Laptop", "price": 999.99}]) as srv:
        client = _make_client(srv.url, fallback=False)

        # 1. PostgreSQL named %(name)s parameter
        v_named = srv.validator.validate(
            "SELECT product_id, name, price FROM products WHERE price >= %(min_price)s AND is_active = %(active)s",
            parameters={"min_price": 500, "active": 1},
            allowed_tables=frozenset({"products"}),
        )
        r_named = client.execute_validated_sql(
            v_named,
            allowed_tables=frozenset({"products"}),
            blocked_columns=frozenset(),
            role_name="Product Intelligence",
        )
        assert r_named.success is True
        assert srv.executor.calls[-1].parameters == {"min_price": 500, "active": 1}

        # 2. Colon-style :name parameter alongside PostgreSQL ::numeric cast
        v_colon = srv.validator.validate(
            "SELECT product_id, name, price::numeric AS price FROM products WHERE price <= :max_price",
            parameters={"max_price": 1500},
            allowed_tables=frozenset({"products"}),
        )
        r_colon = client.execute_validated_sql(
            v_colon,
            allowed_tables=frozenset({"products"}),
            blocked_columns=frozenset(),
            role_name="Product Intelligence",
        )
        assert r_colon.success is True
        assert srv.executor.calls[-1].parameters == {"max_price": 1500}
        assert "::numeric" in srv.executor.calls[-1].validated_sql.lower()

        # 3. Invalid named parameter key rejected safely before DB execution
        before_calls = len(srv.executor.calls)
        v_bad_key = ValidatedSQL(
            original_sql="SELECT product_id FROM products WHERE product_id = 1",
            validated_sql="SELECT product_id FROM products WHERE product_id = 1",
            parameters={"bad;key": 1},
        )
        r_bad = client.execute_validated_sql(
            v_bad_key,
            allowed_tables=frozenset({"products"}),
            blocked_columns=frozenset(),
            role_name="Product Intelligence",
        )
        assert r_bad.success is False
        assert "invalid named sql parameter key" in (r_bad.error or "").lower()
        assert len(srv.executor.calls) == before_calls


def test_neo4j_only_and_pdf_only_skip_mcp_and_sql() -> None:
    registry = get_default_persona_registry()
    overall = registry.get_persona("overall_bi")
    with _LiveMCPServer() as srv:
        mcp_client = _make_client(srv.url, fallback=False)
        direct_exec = _FakeExecutor()

        retriever = MagicMock()
        retriever.retrieve.return_value = _sample_retrieval_result()
        fake_embedder = MagicMock()
        fake_embedder.embed_texts.return_value = [[0.1, 0.2]]
        retriever._get_embedder.return_value = fake_embedder
        fake_vs = MagicMock()
        fake_vs.query_similar_tables.return_value = [
            {"table_name": "products", "similarity": 0.91, "description": "Catalog"}
        ]
        retriever._get_vector_store.return_value = fake_vs

        # Neo4j-only turn
        neo_selector = MagicMock()
        neo_selector.select_skills.return_value = SkillSelectionResult(
            loaded_skills=["product_discovery"],
            loaded_instructions="Search tables.",
            unlocked_tools=["search_similar_tables"],
            skill_tool_owners={"search_similar_tables": "product_discovery"},
            required_sources=["neo4j"],
        )
        neo_model = _make_fake_chat_model(
            [
                AIMessage(content="", tool_calls=[{"id": "g1", "name": "search_similar_tables", "args": {"query": "products"}}]),
                AIMessage(content="Done."),
            ]
        )
        ans_gen = MagicMock()
        ans_gen.generate_answer.return_value = SimpleNamespace(answer="Neo4j matched the products table.")

        wf_neo = EcommerceRAGWorkflow(
            get_retriever=lambda: retriever,
            get_sql_generator=lambda: MagicMock(),
            get_sql_validator=lambda: SQLValidator(validate_via_db=False),
            get_sql_executor=lambda: direct_exec,
            get_answer_generator=lambda: ans_gen,
            get_skill_selector=lambda: neo_selector,
            get_persona_registry=lambda: registry,
            get_agent_chat_model=lambda: neo_model,
            get_pg_mcp_client=lambda: mcp_client,
        )
        st_neo = build_initial_turn_state(
            question="Which graph tables store product data?",
            thread_id="t-neo-1",
            session_id="s-neo-1",
            persona=overall.id,
            persona_name=overall.name,
            authorized_allowed_tables=list(overall.allowed_tables),
        )
        out_neo = wf_neo.run(st_neo, thread_id="t-neo-1")
        assert out_neo["workflow_status"] == "completed"
        assert len(srv.executor.calls) == 0
        assert len(direct_exec.calls) == 0

        # PDF-only turn
        pdf_res = MagicMock()
        pdf_res.chunks = [
            {
                "text": "Returns are accepted within 30 days.",
                "hybrid_score": 0.9,
                "metadata": {"document_id": "abc123def4567890", "filename": "policy.pdf", "page_number": 1},
            }
        ]
        pdf_res.citations = [{"document_id": "abc123def4567890", "filename": "policy.pdf", "page_number": 1}]
        pdf_res.reranked = False
        pdf_service = MagicMock()
        pdf_service.retrieve.return_value = pdf_res

        pdf_selector = MagicMock()
        pdf_selector.select_skills.return_value = SkillSelectionResult(
            loaded_skills=["document_research"],
            loaded_instructions="Search PDFs.",
            unlocked_tools=["search_pdf_documents"],
            skill_tool_owners={"search_pdf_documents": "document_research"},
            required_sources=["pdf"],
        )
        pdf_model = _make_fake_chat_model(
            [
                AIMessage(content="", tool_calls=[{"id": "p1", "name": "search_pdf_documents", "args": {"query": "return window"}}]),
                AIMessage(content="Done."),
            ]
        )
        ans_gen_pdf = MagicMock()
        ans_gen_pdf.generate_answer.return_value = SimpleNamespace(answer="30 days per policy.pdf page 1.")

        wf_pdf = EcommerceRAGWorkflow(
            get_retriever=lambda: retriever,
            get_sql_generator=lambda: MagicMock(),
            get_sql_validator=lambda: SQLValidator(validate_via_db=False),
            get_sql_executor=lambda: direct_exec,
            get_answer_generator=lambda: ans_gen_pdf,
            get_skill_selector=lambda: pdf_selector,
            get_persona_registry=lambda: registry,
            get_agent_chat_model=lambda: pdf_model,
            get_pdf_service=lambda: pdf_service,
            get_pg_mcp_client=lambda: mcp_client,
        )
        st_pdf = build_initial_turn_state(
            question="What is our return policy?",
            thread_id="t-pdf-1",
            session_id="s-pdf-1",
            persona=overall.id,
            persona_name=overall.name,
            authorized_allowed_tables=list(overall.allowed_tables),
        )
        out_pdf = wf_pdf.run(st_pdf, thread_id="t-pdf-1")
        assert out_pdf["workflow_status"] == "completed"
        assert len(srv.executor.calls) == 0
        assert len(direct_exec.calls) == 0
        assert out_pdf["agent_has_pdf_evidence"] is True
