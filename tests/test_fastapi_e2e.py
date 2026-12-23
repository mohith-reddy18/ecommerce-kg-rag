"""End-to-end FastAPI backend tests covering retrieval, PostgreSQL execution, threads, cookies, and health."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from api.app import create_app
from api.service import EcommerceRAGService
from db.pg_connection import PostgresConfig, PostgresConfigError, PostgresConnectionError, PostgresPoolManager, load_postgres_config
from db.schema_extractor import DEFAULT_SCHEMA_JSON_PATH
from nl2sql.answer_generator import AnswerGenerationResult
from nl2sql.sql_generator import SQLGenerationResult
from persistence.conversation_store import InMemoryConversationStore, PostgresConversationStore
from persistence.session_cookies import CookieSettings
from retrieval.hybrid_retriever import (
    RetrievalResult,
    RetrievedColumn,
    RetrievedRelationship,
    RetrievedTable,
)
from sql_guard.executor import ReadOnlyPostgresExecutor
from sql_guard.validator import SQLValidator


def _live_pg_configured() -> bool:
    try:
        load_postgres_config(readonly=True)
        load_postgres_config(readonly=False)
        pool = PostgresPoolManager(readonly=True)
        try:
            return pool.verify_connectivity() >= 15
        finally:
            pool.close()
    except (PostgresConfigError, PostgresConnectionError, Exception):
        return False


class _FakeRetriever:
    def retrieve(self, question: str, top_k: int = 8, max_tables: int = 8, expand_neighbors: bool = True):
        del question, top_k, max_tables, expand_neighbors
        return RetrievalResult(
            question="test",
            tables=[
                RetrievedTable(
                    table_name="customers",
                    description="Customer accounts",
                    primary_keys=["customer_id"],
                    score=0.92,
                    selection_reason="Semantic match",
                    is_seed=True,
                    columns=[
                        RetrievedColumn("customer_id", "INTEGER", "PK", True, False),
                        RetrievedColumn("first_name", "TEXT", "First name", False, False),
                    ],
                ),
                RetrievedTable(
                    table_name="orders",
                    description="Customer orders",
                    primary_keys=["order_id"],
                    score=0.88,
                    selection_reason="FK join",
                    is_join_bridge=True,
                    columns=[
                        RetrievedColumn("order_id", "INTEGER", "PK", True, False),
                        RetrievedColumn("customer_id", "INTEGER", "FK", False, True),
                        RetrievedColumn("total_amount", "NUMERIC", "Total", False, False),
                    ],
                ),
            ],
            relationships=[
                RetrievedRelationship(
                    id="REFERENCES:orders.customer_id->customers.customer_id",
                    source_table="orders",
                    source_column="customer_id",
                    referenced_table="customers",
                    referenced_column="customer_id",
                    on_update="NO ACTION",
                    on_delete="RESTRICT",
                    description="orders.customer_id references customers.customer_id.",
                    selection_reason="Neo4j FK",
                )
            ],
            semantic_hits=[],
            prompt_context="customers & orders",
        )


class _ScriptedSQLGenerator:
    def __init__(self) -> None:
        self.last_history = None

    def generate_sql(
        self,
        question: str,
        retrieval_result,
        conversation_history=None,
        validation_feedback=None,
    ):
        del retrieval_result, validation_feedback
        self.last_history = conversation_history
        q = question.lower()
        if "weather" in q:
            return SQLGenerationResult(
                answerable=False,
                sql=None,
                explanation="The database contains e-commerce tables only and has no weather data.",
                unanswerable_reason="Weather information is not stored in the e-commerce schema.",
            )
        if "delete" in q or "drop" in q:
            return SQLGenerationResult(
                answerable=True,
                sql="DROP TABLE customers",
                explanation="Attempted unsafe SQL.",
            )
        if "revenue" in q or "category" in q:
            return SQLGenerationResult(
                answerable=True,
                sql=(
                    "SELECT cat.name AS category_name, ROUND(SUM(oi.line_total), 2) AS total_revenue "
                    "FROM order_items oi "
                    "JOIN products p ON oi.product_id = p.product_id "
                    "JOIN categories cat ON p.category_id = cat.category_id "
                    "GROUP BY cat.category_id, cat.name "
                    "ORDER BY total_revenue DESC"
                ),
                explanation="Aggregates order item totals by category.",
            )
        return SQLGenerationResult(
            answerable=True,
            sql=(
                "SELECT c.first_name || ' ' || c.last_name AS customer_name, "
                "COUNT(o.order_id) AS order_count, ROUND(SUM(o.total_amount), 2) AS total_spent "
                "FROM customers c JOIN orders o ON c.customer_id = o.customer_id "
                "GROUP BY c.customer_id, c.first_name, c.last_name ORDER BY total_spent DESC"
            ),
            explanation="Joins customers and orders to calculate total spent.",
        )


class _ScriptedAnswerGenerator:
    def generate_answer(
        self,
        question: str,
        sql: str,
        sql_explanation: str,
        columns: list[str],
        rows: list[dict],
        row_count: int,
        truncated: bool = False,
        conversation_history=None,
    ) -> AnswerGenerationResult:
        del question, sql, sql_explanation, columns, truncated, conversation_history
        if row_count == 0:
            return AnswerGenerationResult(answer="No matching records were found.")
        first_row = rows[0]
        return AnswerGenerationResult(
            answer=f"Query returned {row_count} row(s). Top result: {first_row}."
        )


def _build_mock_pg_pool() -> MagicMock:
    pool = MagicMock()
    pool.config = PostgresConfig(
        dsn="postgresql://ro@localhost:5432/ecommerce_rag",
        host="localhost",
        port=5432,
        database="ecommerce_rag",
        user="ecommerce_readonly",
        schema="public",
    )
    pool.verify_connectivity.return_value = 15

    def _ctx():
        conn = MagicMock()
        cur = MagicMock()

        def _exec(query, params=None):
            del params
            q_lower = str(query).lower()
            if "category_name" in q_lower:
                cur.description = [
                    SimpleNamespace(name="category_name"),
                    SimpleNamespace(name="total_revenue"),
                ]
                cur.fetchall.return_value = [
                    {"category_name": "Computers & Accessories", "total_revenue": 2500.0}
                ]
            elif "customer_name" in q_lower:
                cur.description = [
                    SimpleNamespace(name="customer_name"),
                    SimpleNamespace(name="order_count"),
                    SimpleNamespace(name="total_spent"),
                ]
                cur.fetchall.return_value = [
                    {"customer_name": "Liam O'Connor", "order_count": 1, "total_spent": 1249.0},
                    {"customer_name": "Priya Sharma", "order_count": 2, "total_spent": 999.0},
                    {"customer_name": "Sofia Martinez", "order_count": 1, "total_spent": 500.0},
                    {"customer_name": "Aarav Patel", "order_count": 1, "total_spent": 300.0},
                    {"customer_name": "Noah Kim", "order_count": 1, "total_spent": 150.0},
                ]
            else:
                cur.description = []
                cur.fetchall.return_value = []

        cur.execute.side_effect = _exec
        conn.cursor.return_value.__enter__.return_value = cur
        cm = MagicMock()
        cm.__enter__.return_value = conn
        cm.__exit__.return_value = False
        return cm

    pool.connection.side_effect = _ctx
    return pool


class FastAPIEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.uses_live_pg = _live_pg_configured()
        if cls.uses_live_pg:
            cls.pg_pool = PostgresPoolManager(readonly=True)
            cls.pg_admin_pool = PostgresPoolManager(readonly=False)
            cls.conv_store = PostgresConversationStore(cls.pg_admin_pool)
            cls.checkpointer = None
            validate_via_db = True
        else:
            cls.pg_pool = _build_mock_pg_pool()
            cls.pg_admin_pool = None
            cls.conv_store = InMemoryConversationStore()
            cls.checkpointer = InMemorySaver()
            validate_via_db = False

        from types import SimpleNamespace
        from personas_core.skill_selector import SkillSelectionResult

        cls.sql_gen = _ScriptedSQLGenerator()
        cls.service = EcommerceRAGService(
            retriever=_FakeRetriever(),
            sql_generator=cls.sql_gen,
            answer_generator=_ScriptedAnswerGenerator(),
            sql_validator=SQLValidator(
                schema_path=DEFAULT_SCHEMA_JSON_PATH,
                pg_pool=cls.pg_pool,
                max_rows=100,
                validate_via_db=validate_via_db,
            ),
            sql_executor=ReadOnlyPostgresExecutor(pg_pool=cls.pg_pool, timeout_seconds=5.0),
            pg_readonly_pool=cls.pg_pool,
            pg_admin_pool=cls.pg_admin_pool,
            conversation_store=cls.conv_store,
            checkpointer=cls.checkpointer,
            skill_selector=SimpleNamespace(select_skills=lambda **kw: SkillSelectionResult()),
        )
        cls.cookie_cfg = CookieSettings(
            cookie_name="rag_sid",
            secret_key="test-cookie-secret",
            secure=False,
            samesite="lax",
            max_age_seconds=3600,
        )
        cls.app = create_app(service=cls.service, cookie_settings=cls.cookie_cfg)
        cls.client = TestClient(cls.app)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.service.close()
        if cls.uses_live_pg:
            cls.pg_pool.close()
            if cls.pg_admin_pool is not None:
                cls.pg_admin_pool.close()

    def test_health_and_retrieve_endpoints(self) -> None:
        health_res = self.client.get("/api/health")
        self.assertEqual(health_res.status_code, 200)
        health_json = health_res.json()
        self.assertIn(health_json["status"], ("healthy", "degraded"))
        self.assertEqual(health_json["postgresql"]["status"], "ok")
        self.assertEqual(health_json["neo4j"]["status"], "ok")
        self.assertEqual(health_json["neo4j_vector_index"]["status"], "ok")
        self.assertEqual(
            set(health_json.keys()),
            {"status", "postgresql", "neo4j", "neo4j_vector_index", "groq"},
        )

        retrieve_res = self.client.post("/api/retrieve", json={"question": "Show customer orders"})
        self.assertEqual(retrieve_res.status_code, 200)
        body = retrieve_res.json()
        self.assertEqual(len(body["tables"]), 2)
        self.assertEqual(len(body["relationships"]), 1)

        graph_res = self.client.get("/api/graph")
        self.assertEqual(graph_res.status_code, 200)
        graph_json = graph_res.json()
        self.assertEqual(graph_json["table_count"], 15)
        self.assertEqual(graph_json["column_count"], 105)
        self.assertEqual(graph_json["has_column_count"], 105)
        self.assertEqual(graph_json["references_count"], 20)

    def test_chat_executes_postgres_and_returns_structured_response(self) -> None:
        resp = self.client.post(
            "/api/chat",
            json={
                "question": "Which customers spent the most?",
                "history": [{"role": "user", "content": "Hi"}],
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["answerable"])
        self.assertIsNone(data["error"])
        self.assertIsNotNone(data["thread_id"])
        self.assertEqual(data["query_results"]["row_count"], 5)
        self.assertEqual(data["query_results"]["rows"][0]["customer_name"], "Liam O'Connor")
        self.assertEqual(len(self.sql_gen.last_history or []), 1)
        self.assertGreaterEqual(len(data["citations"]), 1)

        resp_cat = self.client.post(
            "/api/chat",
            json={"question": "Show total revenue by category"},
        )
        self.assertEqual(resp_cat.status_code, 200)
        cat_data = resp_cat.json()
        self.assertTrue(cat_data["answerable"])
        self.assertEqual(
            cat_data["query_results"]["rows"][0]["category_name"],
            "Computers & Accessories",
        )

    def test_threads_cookies_persistence_and_cross_session_isolation(self) -> None:
        client_a = TestClient(self.app)
        client_b = TestClient(self.app)

        # Create thread on client A -> receives HttpOnly rag_sid cookie
        t_res = client_a.post("/api/threads", json={"title": "Customer Analysis"})
        self.assertEqual(t_res.status_code, 201)
        set_cookie_hdr = t_res.headers.get("set-cookie", "")
        self.assertIn("rag_sid=", set_cookie_hdr)
        self.assertIn("HttpOnly", set_cookie_hdr)
        tid = t_res.json()["thread_id"]

        # Chat inside that thread with idempotency key
        c1 = client_a.post(
            "/api/chat",
            json={
                "question": "Which customers spent the most?",
                "thread_id": tid,
                "client_request_id": "req-dup-check",
            },
        )
        self.assertEqual(c1.status_code, 200)
        c1_dup = client_a.post(
            "/api/chat",
            json={
                "question": "Which customers spent the most?",
                "thread_id": tid,
                "client_request_id": "req-dup-check",
            },
        )
        self.assertEqual(c1_dup.status_code, 200)

        # Follow-up in same thread automatically receives persisted DB history
        c2 = client_a.post(
            "/api/chat",
            json={"question": "Show total revenue by category", "thread_id": tid},
        )
        self.assertEqual(c2.status_code, 200)
        self.assertGreaterEqual(len(self.sql_gen.last_history or []), 2)

        # List threads and load messages (simulating page refresh)
        list_a = client_a.get("/api/threads")
        self.assertEqual(list_a.status_code, 200)
        self.assertTrue(any(t["thread_id"] == tid for t in list_a.json()["threads"]))

        msgs_res = client_a.get(f"/api/threads/{tid}/messages")
        self.assertEqual(msgs_res.status_code, 200)
        msgs = msgs_res.json()["messages"]
        self.assertEqual(len(msgs), 4)  # 2 turns, no duplicate from req-dup-check
        self.assertIn("generated_sql", msgs[1]["metadata"])
        self.assertIn("citations", msgs[1]["metadata"])

        # Session B must NOT access, chat into, or delete Session A's thread
        self.assertEqual(client_b.get(f"/api/threads/{tid}/messages").status_code, 404)
        self.assertEqual(
            client_b.post("/api/chat", json={"question": "Hi", "thread_id": tid}).status_code,
            404,
        )
        self.assertEqual(client_b.delete(f"/api/threads/{tid}").status_code, 404)

        # Untrusted cross-site Origin must be rejected by CSRF check (HTTP 403)
        csrf_bad = client_a.post(
            "/api/threads",
            json={"title": "CSRF attempt"},
            headers={"Origin": "https://evil-attacker.example"},
        )
        self.assertEqual(csrf_bad.status_code, 403)
        csrf_ok = client_a.post(
            "/api/threads",
            json={"title": "Trusted Origin"},
            headers={"Origin": "http://localhost:5173"},
        )
        self.assertEqual(csrf_ok.status_code, 201)
        client_a.delete(f"/api/threads/{csrf_ok.json()['thread_id']}")

        # Owner deletes thread cleanly
        del_a = client_a.delete(f"/api/threads/{tid}")
        self.assertEqual(del_a.status_code, 200)
        self.assertTrue(del_a.json()["deleted"])
        self.assertEqual(client_a.get(f"/api/threads/{tid}/messages").status_code, 404)

    def test_chat_handles_unanswerable_unsafe_sql_and_invalid_input(self) -> None:
        unans = self.client.post("/api/chat", json={"question": "What is the weather in Tokyo?"})
        self.assertEqual(unans.status_code, 200)
        self.assertFalse(unans.json()["answerable"])
        self.assertIsNone(unans.json()["generated_sql"])

        unsafe = self.client.post("/api/chat", json={"question": "Please drop customers"})
        self.assertEqual(unsafe.status_code, 200)
        self.assertIn("validation failed", (unsafe.json()["error"] or "").lower())
        self.assertEqual(unsafe.json()["query_results"]["row_count"], 0)

        empty = self.client.post("/api/chat", json={"question": ""})
        self.assertEqual(empty.status_code, 422)


if __name__ == "__main__":
    unittest.main()
