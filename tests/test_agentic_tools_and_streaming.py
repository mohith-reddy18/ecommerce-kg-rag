"""Comprehensive tests for skill-specific LLM tools, agentic LangGraph loop, and real-time SSE streaming."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from api.app import create_app
from api.config import AppSettings
from api.events import EventStreamEmitter, sanitize_log_fields
from api.service import EcommerceRAGService
from db.schema_extractor import DEFAULT_SCHEMA_JSON_PATH
from nl2sql.answer_generator import AnswerGenerationResult
from nl2sql.sql_generator import SQLGenerationResult
from persistence.conversation_store import InMemoryConversationStore
from persistence.session_cookies import CookieSettings
from personas_core.registry import PersonaConfigError, PersonaRegistry
from personas_core.skill_selector import RoleSkillSelector
from personas_core.tool_registry import (
    AVAILABLE_BUSINESS_TOOLS,
    ToolExecutionContext,
    build_skill_business_tools,
)
from retrieval.hybrid_retriever import (
    RetrievalResult,
    RetrievedColumn,
    RetrievedRelationship,
    RetrievedTable,
    SemanticHit,
)
from sql_guard.validator import SQLValidator


def _make_sample_retrieval() -> RetrievalResult:
    return RetrievalResult(
        question="Show products",
        tables=[
            RetrievedTable(
                table_name="products",
                description="Catalog products.",
                primary_keys=["product_id"],
                score=0.9,
                selection_reason="Semantic match",
                is_seed=True,
                columns=[
                    RetrievedColumn("product_id", "INTEGER", "PK", True, False),
                    RetrievedColumn("name", "TEXT", "Product name", False, False),
                    RetrievedColumn("price", "NUMERIC", "Price", False, False),
                    RetrievedColumn("is_active", "INTEGER", "Active flag", False, False),
                ],
            ),
            RetrievedTable(
                table_name="categories",
                description="Product categories.",
                primary_keys=["category_id"],
                score=0.82,
                selection_reason="FK join",
                is_join_bridge=True,
                columns=[
                    RetrievedColumn("category_id", "INTEGER", "PK", True, False),
                    RetrievedColumn("name", "TEXT", "Category name", False, False),
                ],
            ),
        ],
        relationships=[
            RetrievedRelationship(
                id="REFERENCES:products.category_id->categories.category_id",
                source_table="products",
                source_column="category_id",
                referenced_table="categories",
                referenced_column="category_id",
                on_update="NO ACTION",
                on_delete="RESTRICT",
                description="products.category_id references categories.category_id",
                selection_reason="Neo4j FK",
            )
        ],
        semantic_hits=[SemanticHit("table:products", "table", "products", None, 0.9, "Catalog products.")],
        prompt_context="Table products, Table categories",
    )


def _parse_sse_events(raw_text: str) -> list[dict]:
    events: list[dict] = []
    for block in raw_text.strip().split("\n\n"):
        data_lines = [
            line[5:].strip()
            for line in block.splitlines()
            if line.startswith("data:")
        ]
        if not data_lines:
            continue
        events.append(json.loads("\n".join(data_lines)))
    return events


class _ScriptedSkillLLM:
    def __init__(self, skills: list[str]) -> None:
        self._skills = skills
        self._round = 0

    def bind_tools(self, tools):
        del tools
        return self

    def invoke(self, messages):
        del messages
        self._round += 1
        if self._round == 1:
            return AIMessage(content="", tool_calls=[{"name": "list_role_skills", "args": {}, "id": "s1"}])
        return AIMessage(
            content="",
            tool_calls=[
                {"name": "load_skill", "args": {"skill_name": sk}, "id": f"s2_{i}"}
                for i, sk in enumerate(self._skills)
            ],
        )


class _ScriptedAgentToolLLM:
    """Calls run_validated_sql_query (and optionally a blocked/duplicate call) then finishes."""

    def __init__(self, calls_per_round: list[list[dict]]) -> None:
        self._calls_per_round = calls_per_round
        self.bound_tool_names: list[str] = []
        self._idx = 0

    def bind_tools(self, tools):
        self.bound_tool_names = [t.name for t in tools]
        return self

    def invoke(self, messages):
        del messages
        if self._idx >= len(self._calls_per_round):
            return AIMessage(content="Done.", tool_calls=[])
        batch = self._calls_per_round[self._idx]
        self._idx += 1
        return AIMessage(content="", tool_calls=batch)


class _StreamingAnswerStub:
    def __init__(self, chunks: list[str]) -> None:
        self._chunks = chunks

    def generate_answer(self, **kw) -> AnswerGenerationResult:
        del kw
        return AnswerGenerationResult(answer="".join(self._chunks))

    def stream_answer(self, on_token=None, **kw) -> AnswerGenerationResult:
        del kw
        for ch in self._chunks:
            if on_token is not None:
                on_token(ch)
        return AnswerGenerationResult(answer="".join(self._chunks))


class AgenticToolsAndStreamingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.registry = PersonaRegistry()
        cls.validator = SQLValidator(
            schema_path=DEFAULT_SCHEMA_JSON_PATH,
            max_rows=50,
            validate_via_db=False,
        )

    def _settings(self) -> AppSettings:
        return AppSettings(
            cors_origins=["http://localhost:5173"],
            pg_schema="public",
            schema_path=DEFAULT_SCHEMA_JSON_PATH,
            neo4j_table_vector_index="table_idx",
            neo4j_column_vector_index="col_idx",
            embedding_model="stub",
            sql_max_rows=50,
            sql_timeout_seconds=5.0,
            retrieval_top_k=8,
            retrieval_max_tables=9,
        )

    def test_all_15_skills_declare_valid_tools_and_unknown_tool_rejected(self) -> None:
        overall = self.registry.get_persona("overall_bi")
        self.assertEqual(len(overall.skills), 16)
        self.assertIn("document_research", overall.skills)
        for sk_id in overall.skills:
            sk = self.registry.get_skill(sk_id)
            self.assertIsNotNone(sk)
            assert sk is not None
            self.assertTrue(len(sk.tools) > 0, f"Skill {sk_id} has no declared tools")
            for tool_name in sk.tools:
                self.assertIn(tool_name, AVAILABLE_BUSINESS_TOOLS)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            s_dir = root / "skills"
            p_dir = root / "personas"
            s_dir.mkdir()
            p_dir.mkdir()
            (s_dir / "bad.yaml").write_text(
                "id: bad_skill\nname: bad_skill\ndomain: sales\ndescription: Bad\ninstructions: X\ntools:\n  - drop_all_tables\n",
                encoding="utf-8",
            )
            (p_dir / "p.yaml").write_text(
                "id: overall_bi\nname: Overall\ndescription: D\nallowed_tables: [products]\nskills: [bad_skill]\n",
                encoding="utf-8",
            )
            with self.assertRaises(PersonaConfigError):
                PersonaRegistry(personas_dir=p_dir, skills_dir=s_dir)

    def test_skill_unlocked_tools_enforce_rbac_and_reuse_existing_functions(self) -> None:
        ret = _make_sample_retrieval()
        retriever = SimpleNamespace(
            retrieve=lambda question, **kw: ret,
            _get_embedder=lambda: SimpleNamespace(embed_texts=lambda ts: [[0.1, 0.2, 0.3] for _ in ts]),
            _get_vector_store=lambda: SimpleNamespace(
                query_similar_tables=lambda vec, top_k=5: [
                    {"table_name": "customers", "similarity": 0.9, "description": "Private"},
                    {"table_name": "products", "similarity": 0.8, "description": "Public"},
                ],
                query_similar_columns=lambda vec, top_k=5: [
                    {"table_name": "customers", "column_name": "email", "similarity": 0.9, "description": "Email"},
                    {"table_name": "products", "column_name": "name", "similarity": 0.8, "description": "Name"},
                ],
            ),
        )
        executor = SimpleNamespace(
            execute=lambda validated: MagicMock(
                success=True,
                sql=validated.validated_sql,
                columns=["name"],
                rows=[{"name": "ApexBook 14"}],
                row_count=1,
                duration_ms=2.0,
                truncated=False,
                error=None,
            )
        )
        ctx = ToolExecutionContext(
            allowed_tables=frozenset({"products", "categories"}),
            blocked_columns=frozenset({"customers.email"}),
            role_name="Product Intelligence",
            skill_tool_owners={"run_validated_sql_query": "product_discovery"},
            retrieved_result=ret,
        )
        tools, tool_map = build_skill_business_tools(
            unlocked_tool_names=["search_similar_tables", "search_similar_columns", "run_validated_sql_query"],
            context=ctx,
            retriever=retriever,
            sql_validator=self.validator,
            sql_executor=executor,
        )
        self.assertEqual(len(tools), 3)
        self.assertNotIn("build_sql_citations", tool_map)

        # Vector tools filter out unauthorized table & blocked column
        t_out = json.loads(tool_map["search_similar_tables"].invoke({"query": "customers", "top_k": 5}))
        self.assertEqual([t["table_name"] for t in t_out["tables"]], ["products"])
        c_out = json.loads(tool_map["search_similar_columns"].invoke({"query": "email", "top_k": 5}))
        self.assertEqual([c["table_name"] for c in c_out["columns"]], ["products"])

        # SQL tool blocks unauthorized table even if LLM requests it
        denied = json.loads(
            tool_map["run_validated_sql_query"].invoke(
                {"sql": "SELECT email FROM customers", "explanation": "Try leak"}
            )
        )
        self.assertEqual(denied["status"], "validation_error")
        self.assertIsNone(ctx.last_sql)

        # Valid SQL executes through validator + executor
        ok = json.loads(
            tool_map["run_validated_sql_query"].invoke(
                {"sql": "SELECT name FROM products WHERE is_active = 1 LIMIT 3", "explanation": "Active products"}
            )
        )
        self.assertEqual(ok["status"], "ok")
        self.assertEqual(ok["row_count"], 1)

    def test_sse_stream_agentic_multi_tool_execution_token_streaming_and_persistence(self) -> None:
        ret = _make_sample_retrieval()
        retriever = SimpleNamespace(
            retrieve=lambda question, **kw: ret,
            _get_embedder=lambda: SimpleNamespace(embed_texts=lambda ts: [[0.1, 0.2, 0.3] for _ in ts]),
            _get_vector_store=lambda: SimpleNamespace(
                query_similar_tables=lambda vec, top_k=5: [
                    {"table_name": "products", "similarity": 0.9, "description": "Catalog products"}
                ],
                query_similar_columns=lambda vec, top_k=5: [],
            ),
        )
        executor = SimpleNamespace(
            execute=lambda validated: MagicMock(
                success=True,
                sql=validated.validated_sql,
                columns=["name"],
                rows=[{"name": "ApexBook 14"}],
                row_count=1,
                duration_ms=4.0,
                truncated=False,
                error=None,
            )
        )
        # Round 1: valid analyze_revenue call + duplicate identical call (skipped) + unauthorized tool (blocked)
        agent_llm = _ScriptedAgentToolLLM(
            calls_per_round=[
                [
                    {
                        "name": "analyze_revenue",
                        "args": {"group_by": "category", "payment_status": "completed"},
                        "id": "a1",
                    },
                    {
                        "name": "analyze_revenue",
                        "args": {"group_by": "category", "payment_status": "completed"},
                        "id": "a1_dup",
                    },
                    {
                        "name": "not_unlocked_tool",
                        "args": {},
                        "id": "a1_bad",
                    },
                ],
                [
                    {"name": "build_sql_citations", "args": {}, "id": "a2"},
                ],
            ]
        )
        store = InMemoryConversationStore()
        svc = EcommerceRAGService(
            settings=self._settings(),
            retriever=retriever,
            sql_generator=SimpleNamespace(
                generate_sql=lambda **kw: SQLGenerationResult(True, "SELECT name FROM products LIMIT 1", "fallback")
            ),
            answer_generator=_StreamingAnswerStub(["Found ", "ApexBook ", "14."]),
            sql_validator=self.validator,
            sql_executor=executor,
            conversation_store=store,
            checkpointer=InMemorySaver(),
            persona_registry=self.registry,
            skill_selector=RoleSkillSelector(
                registry=self.registry,
                chat_model=_ScriptedSkillLLM(["revenue_analytics", "inventory_risk"]),
            ),
            agent_chat_model=agent_llm,
        )
        app = create_app(
            service=svc,
            cookie_settings=CookieSettings("rag_sid", "unit-secret-key-12345", False, "lax", 3600),
        )
        client = TestClient(app)

        # SSE stream returns proper headers and ordered events
        resp = client.post(
            "/api/chat/stream",
            json={"question": "Check product revenue and stock", "persona": "overall_bi"},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn("text/event-stream", resp.headers.get("content-type", ""))
        self.assertEqual(resp.headers.get("x-accel-buffering"), "no")
        self.assertIn("no-store", resp.headers.get("cache-control", ""))

        events = _parse_sse_events(resp.text)
        types = [e["event_type"] for e in events]
        ids = [e["event_id"] for e in events]
        self.assertEqual(ids, sorted(ids))
        self.assertIn("request.started", types)
        self.assertIn("request.accepted", types)
        self.assertIn("persona.selected", types)
        self.assertIn("retrieval.completed", types)
        self.assertIn("skill.loaded", types)
        self.assertIn("tool.completed", types)
        self.assertIn("sql_validation.completed", types)
        self.assertIn("sql_execution.completed", types)
        self.assertIn("answer.started", types)
        self.assertIn("answer.token", types)
        self.assertIn("answer.completed", types)
        self.assertEqual(types[-1], "request.completed")

        # Progressive streamed tokens concatenate cleanly to exact final answer (no duplication)
        streamed_text = "".join(e["data"]["delta"] for e in events if e["event_type"] == "answer.token")
        final_payload = events[-1]["data"]["response"]
        self.assertEqual(streamed_text, "Found ApexBook 14.")
        self.assertEqual(final_payload["answer"], "Found ApexBook 14.")
        self.assertEqual(final_payload["loaded_skills"], ["revenue_analytics", "inventory_risk"])
        self.assertIn("analyze_revenue", agent_llm.bound_tool_names)
        self.assertIn("check_inventory_risk", agent_llm.bound_tool_names)
        self.assertIn("build_sql_citations", agent_llm.bound_tool_names)
        self.assertNotIn("run_validated_sql_query", agent_llm.bound_tool_names)
        self.assertNotIn("search_similar_columns", agent_llm.bound_tool_names)

        # Duplicate & unauthorized calls were safely handled
        statuses = {c["status"] for c in final_payload["agent_tool_calls"]}
        self.assertIn("ok", statuses)
        self.assertIn("duplicate_skipped", statuses)
        self.assertIn("unauthorized", statuses)

        # Persisted assistant message retains real execution timeline without raw token spam
        tid = final_payload["thread_id"]
        msgs = client.get(f"/api/threads/{tid}/messages").json()["messages"]
        self.assertEqual(len(msgs), 2)
        asst_meta = msgs[1]["metadata"]
        self.assertTrue(len(asst_meta["execution_timeline"]) > 0)
        self.assertFalse(any(e["event_type"] == "answer.token" for e in asst_meta["execution_timeline"]))

    def test_event_emitter_redacts_secrets_and_pii(self) -> None:
        emitter = EventStreamEmitter(thread_id="t1")
        ev = emitter.emit(
            "tool.completed",
            stage="tool",
            status="completed",
            data={"api_key": "gsk_secret", "email": "alice@example.com", "summary": "OK"},
        )
        assert ev is not None
        self.assertEqual(ev.data["api_key"], "[REDACTED]")
        self.assertEqual(ev.data["email"], "[REDACTED]")
        self.assertEqual(ev.data["summary"], "OK")

    def test_stale_citations_cleared_and_different_sql_does_not_overwrite(self) -> None:
        ret = _make_sample_retrieval()
        retriever = SimpleNamespace(retrieve=lambda question, **kw: ret)
        executor = SimpleNamespace(
            execute=lambda validated: MagicMock(
                success=True,
                sql=validated.validated_sql,
                columns=["id"],
                rows=[{"id": 1}],
                row_count=1,
                duration_ms=1.0,
                truncated=False,
                error=None,
            )
        )
        ctx = ToolExecutionContext(
            allowed_tables=frozenset({"products", "categories"}),
            blocked_columns=frozenset(),
            role_name="Overall Business Intelligence",
            retrieved_result=ret,
        )
        _, tool_map = build_skill_business_tools(
            unlocked_tool_names=["run_validated_sql_query", "build_sql_citations"],
            context=ctx,
            retriever=retriever,
            sql_validator=self.validator,
            sql_executor=executor,
        )
        tool_map["run_validated_sql_query"].invoke(
            {"sql": "SELECT product_id FROM products LIMIT 1", "explanation": "First"}
        )
        tool_map["build_sql_citations"].invoke({})
        self.assertEqual(len(ctx.last_citations), 1)
        self.assertEqual(ctx.last_citations[0]["table_name"], "products")

        # Hypothetical SQL passed to build_sql_citations must NOT overwrite executed query citations
        tool_map["build_sql_citations"].invoke({"sql": "SELECT category_id FROM categories LIMIT 1"})
        self.assertEqual(ctx.last_citations[0]["table_name"], "products")

        # Second executed SQL must clear stale citations from the first query
        tool_map["run_validated_sql_query"].invoke(
            {"sql": "SELECT category_id FROM categories LIMIT 1", "explanation": "Second"}
        )
        self.assertEqual(ctx.last_citations, [])

    def test_agent_validation_error_status_and_fallback_feedback(self) -> None:
        ret = _make_sample_retrieval()
        seen_feedback: list[str | None] = []
        retriever = SimpleNamespace(retrieve=lambda question, **kw: ret)
        executor = SimpleNamespace(
            execute=lambda validated: MagicMock(
                success=True,
                sql=validated.validated_sql,
                columns=["name"],
                rows=[{"name": "ApexBook 14"}],
                row_count=1,
                duration_ms=1.0,
                truncated=False,
                error=None,
            )
        )
        # Sales persona with analyze_revenue called against a principal restricted to products only
        # triggers a genuine SQLValidator RBAC validation_error and passes feedback to fallback.
        agent_llm = _ScriptedAgentToolLLM(
            calls_per_round=[
                [
                    {
                        "name": "analyze_revenue",
                        "args": {"group_by": "category", "payment_status": "completed"},
                        "id": "restricted_sql",
                    }
                ]
            ]
        )

        def _fake_sql_gen(**kw):
            seen_feedback.append(kw.get("validation_feedback"))
            return SQLGenerationResult(True, "SELECT name FROM products LIMIT 1", "Safe fallback")

        from unittest.mock import patch

        svc = EcommerceRAGService(
            settings=self._settings(),
            retriever=retriever,
            sql_generator=SimpleNamespace(generate_sql=_fake_sql_gen),
            answer_generator=_StreamingAnswerStub(["OK"]),
            sql_validator=self.validator,
            sql_executor=executor,
            conversation_store=InMemoryConversationStore(),
            checkpointer=InMemorySaver(),
            persona_registry=self.registry,
            skill_selector=RoleSkillSelector(
                registry=self.registry,
                chat_model=_ScriptedSkillLLM(["revenue_analytics"]),
            ),
            agent_chat_model=agent_llm,
        )
        app = create_app(
            service=svc,
            cookie_settings=CookieSettings("rag_sid", "unit-secret-key-12345", False, "lax", 3600),
        )
        client = TestClient(app)
        with patch.dict("os.environ", {"RBAC_ALLOWED_TABLES": "products"}, clear=False):
            resp = client.post("/api/chat/stream", json={"question": "List products", "persona": "overall_bi"})
        self.assertEqual(resp.status_code, 200)
        events = _parse_sse_events(resp.text)
        types = [e["event_type"] for e in events]
        self.assertIn("tool.available", types)
        final_payload = events[-1]["data"]["response"]
        self.assertEqual(final_payload["agent_tool_calls"][0]["status"], "validation_error")
        self.assertTrue(seen_feedback and seen_feedback[0] is not None)

    def test_no_matching_tool_routes_to_unanswerable_without_sql_fallback(self) -> None:
        ret = _make_sample_retrieval()
        sql_gen_calls = {"count": 0}

        class _NoMatchingToolAgent:
            def bind_tools(self, tools):
                del tools
                return self

            def invoke(self, messages):
                del messages
                return AIMessage(
                    content="NO_MATCHING_TOOL: Revenue analysis tool is not unlocked for the loaded skill.",
                    tool_calls=[],
                )

        def _fake_sql_gen(**kw):
            sql_gen_calls["count"] += 1
            return SQLGenerationResult(True, "SELECT name FROM products LIMIT 1", "should not run")

        svc = EcommerceRAGService(
            settings=self._settings(),
            retriever=SimpleNamespace(retrieve=lambda question, **kw: ret),
            sql_generator=SimpleNamespace(generate_sql=_fake_sql_gen),
            answer_generator=_StreamingAnswerStub(["OK"]),
            sql_validator=self.validator,
            sql_executor=SimpleNamespace(execute=lambda v: None),
            conversation_store=InMemoryConversationStore(),
            checkpointer=InMemorySaver(),
            persona_registry=self.registry,
            skill_selector=RoleSkillSelector(
                registry=self.registry,
                chat_model=_ScriptedSkillLLM(["payment_reconciliation"]),
            ),
            agent_chat_model=_NoMatchingToolAgent(),
        )
        app = create_app(
            service=svc,
            cookie_settings=CookieSettings("rag_sid", "unit-secret-key-12345", False, "lax", 3600),
        )
        resp = TestClient(app).post(
            "/api/chat/stream",
            json={"question": "What is our completed revenue by category?", "persona": "sales"},
        )
        self.assertEqual(resp.status_code, 200)
        events = _parse_sse_events(resp.text)
        final_payload = events[-1]["data"]["response"]
        self.assertFalse(final_payload["answerable"])
        self.assertEqual(sql_gen_calls["count"], 0)
        self.assertIn("reconcile_payments", final_payload["answer"])
        self.assertIn("Revenue analysis tool", final_payload["answer"])

    def test_all_15_dedicated_skill_tools_unique_and_sql_valid(self) -> None:
        expected_primary_tools = {
            "revenue_analytics": ("analyze_revenue", {"group_by": "category", "payment_status": "completed"}),
            "payment_reconciliation": ("reconcile_payments", {"payment_status": "all", "mismatches_only": False}),
            "customer_insights": ("get_customer_insights", {"include_zero_activity": True, "limit": 25}),
            "customer_lookup": ("lookup_customer_profile", {"search_term": "Priya Sharma"}),
            "order_fulfillment": ("track_order_fulfillment", {"shipment_status": "all"}),
            "review_triage": ("triage_verified_reviews", {"verified_only": True, "max_rating": 5, "limit": 25}),
            "inventory_risk": ("check_inventory_risk", {"below_reorder_only": False, "limit": 25}),
            "supplier_health": ("evaluate_supplier_health", {"country": "", "sort_by": "revenue"}),
            "catalog_hierarchy": ("rollup_category_hierarchy", {"include_empty": True}),
            "product_discovery": ("browse_active_catalog", {"category_name": "", "active_only": True, "limit": 25}),
            "product_performance": ("analyze_product_performance", {"sort_by": "revenue", "limit": 20}),
            "review_summary": ("summarize_product_reviews", {"product_name": "", "limit": 20}),
            "active_offers": ("list_active_offers", {"active_only": True}),
            "cart_conversion": ("analyze_cart_demand", {"cart_status": "all", "limit": 25}),
            "promotion_audit": ("audit_promotions", {"active_only": False}),
        }
        overall = self.registry.get_persona("overall_bi")
        self.assertEqual(set(overall.skills) - {"document_research"}, set(expected_primary_tools.keys()))

        seen_primary: set[str] = set()
        for sk_id, (tool_name, _) in expected_primary_tools.items():
            sk = self.registry.get_skill(sk_id)
            assert sk is not None
            self.assertNotIn("run_validated_sql_query", sk.tools, f"{sk_id} must not share run_validated_sql_query")
            self.assertIn(tool_name, sk.tools, f"{sk_id} must declare {tool_name}")
            self.assertNotIn(tool_name, seen_primary)
            seen_primary.add(tool_name)

        executed_sqls: list[tuple[str, list]] = []
        executor = SimpleNamespace(
            execute=lambda validated: (
                executed_sqls.append((validated.validated_sql, list(validated.parameters or []))),
                MagicMock(
                    success=True,
                    sql=validated.validated_sql,
                    columns=["ok"],
                    rows=[{"ok": 1}],
                    row_count=1,
                    duration_ms=1.0,
                    truncated=False,
                    error=None,
                ),
            )[1]
        )
        ctx = ToolExecutionContext(
            allowed_tables=frozenset(overall.allowed_tables),
            blocked_columns=frozenset({"customers.email", "customers.phone", "suppliers.contact_email"}),
            role_name=overall.name,
            retrieved_result=_make_sample_retrieval(),
        )
        _, tool_map = build_skill_business_tools(
            unlocked_tool_names=[t for t, _ in expected_primary_tools.values()],
            context=ctx,
            retriever=SimpleNamespace(retrieve=lambda question, **kw: _make_sample_retrieval()),
            sql_validator=self.validator,
            sql_executor=executor,
        )
        for sk_id, (tool_name, args) in expected_primary_tools.items():
            raw = tool_map[tool_name].invoke(args)
            parsed = json.loads(raw)
            self.assertEqual(parsed.get("status"), "ok", f"{sk_id}/{tool_name} failed validation: {parsed}")
        self.assertEqual(len(executed_sqls), 15)

    def test_cancelled_stream_stops_workflow_and_skips_persistence(self) -> None:
        calls = {"retrieve": 0, "sql_gen": 0}
        ret = _make_sample_retrieval()

        def _ret(question, **kw):
            calls["retrieve"] += 1
            return ret

        def _sql_gen(**kw):
            calls["sql_gen"] += 1
            return SQLGenerationResult(True, "SELECT name FROM products LIMIT 1", "fallback")

        store = InMemoryConversationStore()
        svc = EcommerceRAGService(
            settings=self._settings(),
            retriever=SimpleNamespace(retrieve=_ret),
            sql_generator=SimpleNamespace(generate_sql=_sql_gen),
            answer_generator=_StreamingAnswerStub(["Hi"]),
            sql_validator=self.validator,
            sql_executor=SimpleNamespace(execute=lambda v: None),
            conversation_store=store,
            checkpointer=InMemorySaver(),
            persona_registry=self.registry,
            skill_selector=RoleSkillSelector(
                registry=self.registry,
                chat_model=_ScriptedSkillLLM(["revenue_analytics"]),
            ),
        )
        emitter = EventStreamEmitter(thread_id="cancel-t")
        emitter.cancel()

        from api.schemas import ChatRequest

        with self.assertRaises(InterruptedError):
            svc.chat(
                ChatRequest(question="Show products", persona="overall_bi"),
                session_id="s-cancel",
                event_emitter=emitter,
            )
        self.assertEqual(calls["retrieve"], 0)
        self.assertEqual(calls["sql_gen"], 0)
        self.assertEqual(svc.list_threads("s-cancel").threads[0].message_count, 0)

    def test_concurrent_sse_requests_do_not_leak_events_or_state(self) -> None:
        import concurrent.futures

        ret = _make_sample_retrieval()
        store = InMemoryConversationStore()
        svc = EcommerceRAGService(
            settings=self._settings(),
            retriever=SimpleNamespace(retrieve=lambda question, **kw: ret),
            sql_generator=SimpleNamespace(
                generate_sql=lambda **kw: SQLGenerationResult(True, "SELECT name FROM products LIMIT 1", "ok")
            ),
            answer_generator=SimpleNamespace(
                generate_answer=lambda **kw: AnswerGenerationResult(answer=f"ANS:{kw['question']}"),
                stream_answer=lambda on_token=None, **kw: (
                    on_token(f"ANS:{kw['question']}") if on_token else None,
                    AnswerGenerationResult(answer=f"ANS:{kw['question']}"),
                )[1],
            ),
            sql_validator=self.validator,
            sql_executor=SimpleNamespace(
                execute=lambda v: MagicMock(
                    success=True,
                    sql=v.validated_sql,
                    columns=["name"],
                    rows=[{"name": "Item"}],
                    row_count=1,
                    duration_ms=1.0,
                    truncated=False,
                    error=None,
                )
            ),
            conversation_store=store,
            checkpointer=InMemorySaver(),
            persona_registry=self.registry,
            skill_selector=RoleSkillSelector(
                registry=self.registry,
                chat_model=_ScriptedSkillLLM([]),
            ),
        )
        app = create_app(
            service=svc,
            cookie_settings=CookieSettings("rag_sid", "unit-secret-key-12345", False, "lax", 3600),
        )

        def _run_one(label: str):
            c = TestClient(app)
            r = c.post("/api/chat/stream", json={"question": label, "persona": "overall_bi"})
            evs = _parse_sse_events(r.text)
            req_ids = {e["request_id"] for e in evs}
            return label, r.status_code, req_ids, evs[-1]["data"]["response"]["answer"]

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_run_one, ["Q_ALPHA", "Q_BETA", "Q_GAMMA", "Q_DELTA"]))

        seen_req_ids: set[str] = set()
        for label, status, req_ids, ans in results:
            self.assertEqual(status, 200)
            self.assertEqual(len(req_ids), 1)
            self.assertEqual(ans, f"ANS:{label}")
            self.assertTrue(req_ids.isdisjoint(seen_req_ids))
            seen_req_ids.update(req_ids)

    def test_multi_query_agent_preserves_prior_evidence_and_retries_transient_429(self) -> None:
        ret = _make_sample_retrieval()
        retriever = SimpleNamespace(retrieve=lambda question, **kw: ret)

        class _RateLimitOnceAgent:
            def __init__(self) -> None:
                self.calls = 0

            def bind_tools(self, tools):
                del tools
                return self

            def invoke(self, messages):
                del messages
                self.calls += 1
                if self.calls == 1:
                    err = RuntimeError("Rate limit reached. Please try again in 0.1s.")
                    err.status_code = 429  # type: ignore[attr-defined]
                    raise err
                if self.calls == 2:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "analyze_revenue",
                                "args": {"group_by": "category", "payment_status": "completed"},
                                "id": "q1",
                            }
                        ],
                    )
                if self.calls == 3:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "check_inventory_risk",
                                "args": {"below_reorder_only": False, "limit": 10},
                                "id": "q2",
                            }
                        ],
                    )
                return AIMessage(content="Done.", tool_calls=[])

        seen_expl: list[str] = []

        def _capture_answer(on_token=None, **kw):
            seen_expl.append(str(kw.get("sql_explanation") or ""))
            if on_token:
                on_token("Combined answer.")
            return AnswerGenerationResult(answer="Combined answer.")

        executor = SimpleNamespace(
            execute=lambda v: MagicMock(
                success=True,
                sql=v.validated_sql,
                columns=["val"],
                rows=[{"val": "ok_q1" if "products" in v.validated_sql else "ok_q2"}],
                row_count=1,
                duration_ms=1.0,
                truncated=False,
                error=None,
            )
        )
        svc = EcommerceRAGService(
            settings=self._settings(),
            retriever=retriever,
            sql_generator=SimpleNamespace(
                generate_sql=lambda **kw: SQLGenerationResult(True, "SELECT 1", "should not run")
            ),
            answer_generator=SimpleNamespace(generate_answer=_capture_answer, stream_answer=_capture_answer),
            sql_validator=self.validator,
            sql_executor=executor,
            conversation_store=InMemoryConversationStore(),
            checkpointer=InMemorySaver(),
            persona_registry=self.registry,
            skill_selector=RoleSkillSelector(
                registry=self.registry,
                chat_model=_ScriptedSkillLLM(["revenue_analytics", "inventory_risk"]),
            ),
            agent_chat_model=_RateLimitOnceAgent(),
        )
        app = create_app(
            service=svc,
            cookie_settings=CookieSettings("rag_sid", "unit-secret-key-12345", False, "lax", 3600),
        )
        resp = TestClient(app).post("/api/chat/stream", json={"question": "Compare", "persona": "overall_bi"})
        self.assertEqual(resp.status_code, 200)
        events = _parse_sse_events(resp.text)
        final_resp = events[-1]["data"]["response"]
        self.assertEqual(len(final_resp["agent_tool_calls"]), 2)
        self.assertEqual(final_resp["timings"].get("sql_gen_ms"), None)
        self.assertIn("Prior query #1", seen_expl[0])
        self.assertIn("ok_q1", seen_expl[0])


if __name__ == "__main__":
    unittest.main()

