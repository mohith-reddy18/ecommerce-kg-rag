"""Audit regression tests covering type compatibility, API edge cases, LLM failure safety, and deployment configs."""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from api.app import create_app
from api.service import EcommerceRAGService
from db.connection import PROJECT_ROOT
from db.schema_extractor import DEFAULT_SCHEMA_JSON_PATH
from db.type_compatibility import are_types_compatible, normalize_db_type
from persistence.conversation_store import InMemoryConversationStore
from persistence.session_cookies import CookieSettings, load_cookie_settings
from retrieval.hybrid_retriever import (
    RetrievalResult,
    RetrievedColumn,
    RetrievedTable,
)
from semantic_gen.groq_client import GroqGenerationError
from sql_guard.executor import ReadOnlyPostgresExecutor
from sql_guard.validator import SQLValidator


class DatabaseTypeCompatibilityTests(unittest.TestCase):
    def test_equivalent_sqlite_and_postgres_types(self) -> None:
        self.assertTrue(are_types_compatible("INTEGER", "INTEGER"))
        self.assertTrue(are_types_compatible("SMALLINT", "INTEGER"))
        self.assertTrue(are_types_compatible("BIGINT", "INTEGER"))
        self.assertTrue(are_types_compatible("NUMERIC", "REAL"))
        self.assertTrue(are_types_compatible("NUMERIC(12, 2)", "REAL"))
        self.assertTrue(are_types_compatible("DOUBLE PRECISION", "REAL"))
        self.assertTrue(are_types_compatible("VARCHAR(255)", "TEXT"))
        self.assertTrue(are_types_compatible("CHARACTER VARYING", "TEXT"))
        self.assertTrue(are_types_compatible("TIMESTAMP WITH TIME ZONE", "TEXT"))
        self.assertTrue(are_types_compatible("TIMESTAMPTZ", "TIMESTAMP WITH TIME ZONE"))
        self.assertEqual(normalize_db_type("numeric(10, 2)"), "NUMERIC")

    def test_genuinely_incompatible_types_are_rejected(self) -> None:
        self.assertFalse(are_types_compatible("INTEGER", "TEXT"))
        self.assertFalse(are_types_compatible("TEXT", "INTEGER"))
        self.assertFalse(are_types_compatible("TEXT", "TIMESTAMP WITH TIME ZONE"))
        self.assertFalse(are_types_compatible("NUMERIC", "INTEGER"))
        self.assertFalse(are_types_compatible("INTEGER", "NUMERIC"))
        self.assertFalse(are_types_compatible("TEXT", "NUMERIC"))
        self.assertFalse(are_types_compatible("BOOLEAN", "TEXT"))
        self.assertFalse(are_types_compatible("TIMESTAMP", "INTEGER"))
        self.assertFalse(are_types_compatible("", "TEXT"))


class BackendFailureAndValidationRegressionTests(unittest.TestCase):
    def test_production_cookie_secret_must_not_be_missing_or_placeholder(self) -> None:
        with patch.dict(os.environ, {"APP_ENV": "production", "COOKIE_SECRET": ""}, clear=False):
            with self.assertRaises(ValueError):
                load_cookie_settings()
        with patch.dict(
            os.environ,
            {"APP_ENV": "production", "COOKIE_SECRET": "replace_with_random_hex_secret"},
            clear=False,
        ):
            with self.assertRaises(ValueError):
                load_cookie_settings()

    def test_invalid_json_and_failed_llm_do_not_corrupt_or_save_partial_messages(self) -> None:
        class _MiniRetriever:
            def retrieve(self, question: str, top_k: int = 8, max_tables: int = 9):
                del question, top_k, max_tables
                return RetrievalResult(
                    question="x",
                    tables=[
                        RetrievedTable(
                            table_name="customers",
                            description="Customers",
                            primary_keys=["customer_id"],
                            score=0.9,
                            selection_reason="hit",
                            is_seed=True,
                            columns=[RetrievedColumn("customer_id", "INTEGER", "PK", True, False)],
                        )
                    ],
                    relationships=[],
                    semantic_hits=[],
                    prompt_context="Table customers",
                )

        class _FailingSQLGen:
            def generate_sql(self, **kwargs):
                del kwargs
                raise GroqGenerationError("Simulated upstream Groq outage")

        store = InMemoryConversationStore()
        svc = EcommerceRAGService(
            retriever=_MiniRetriever(),
            sql_generator=_FailingSQLGen(),
            sql_validator=SQLValidator(schema_path=DEFAULT_SCHEMA_JSON_PATH, validate_via_db=False),
            sql_executor=ReadOnlyPostgresExecutor(),
            conversation_store=store,
            checkpointer=InMemorySaver(),
        )
        app = create_app(
            service=svc,
            cookie_settings=CookieSettings("rag_sid", "unit-secret", False, "lax", 3600),
        )
        client = TestClient(app)

        # Invalid JSON returns HTTP 422, not 500
        bad_json = client.post(
            "/api/chat",
            content="{invalid json",
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(bad_json.status_code, 422)

        # Missing thread returns HTTP 404
        t_res = client.post("/api/threads", json={"title": "LLM Fail Test"})
        self.assertEqual(t_res.status_code, 201)
        tid = t_res.json()["thread_id"]

        # Failed LLM call returns HTTP 502 and persists zero misleading messages
        fail_res = client.post("/api/chat", json={"question": "Show customers", "thread_id": tid})
        self.assertEqual(fail_res.status_code, 502)

        msgs_res = client.get(f"/api/threads/{tid}/messages")
        self.assertEqual(msgs_res.status_code, 200)
        self.assertEqual(msgs_res.json()["messages"], [])

        # Tampered/invalid rag_sid cookie triggers fresh cookie + 404 on thread owned by other session
        client.cookies.clear()
        tampered_res = client.get(
            f"/api/threads/{tid}/messages",
            headers={"Cookie": "rag_sid=tampered.badsignature"},
        )
        self.assertEqual(tampered_res.status_code, 404)
        svc.close()

    def test_postgres_operational_error_returns_503_not_500_and_concurrent_thread_serialization(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        import time
        import psycopg
        from unittest.mock import MagicMock
        from nl2sql.answer_generator import AnswerGenerationResult
        from nl2sql.sql_generator import SQLGenerationResult
        from persistence.conversation_store import PostgresConversationStore

        # 1. OperationalError in PostgresConversationStore maps cleanly to HTTP 503
        broken_pool = MagicMock()
        broken_pool.connection.side_effect = psycopg.OperationalError("connection lost")
        failing_svc = EcommerceRAGService(
            conversation_store=PostgresConversationStore(broken_pool),
            checkpointer=InMemorySaver(),
        )
        failing_app = create_app(
            service=failing_svc,
            cookie_settings=CookieSettings("rag_sid", "unit-secret", False, "lax", 3600),
        )
        failing_client = TestClient(failing_app)
        self.assertEqual(failing_client.get("/api/threads").status_code, 503)

        # 2. Concurrent /api/chat calls on the same thread_id serialize without interleaving
        class _ConcurrentRetriever:
            def retrieve(self, question: str, top_k: int = 8, max_tables: int = 9):
                del question, top_k, max_tables
                return RetrievalResult(
                    question="x",
                    tables=[
                        RetrievedTable(
                            table_name="customers",
                            description="Customers",
                            primary_keys=["customer_id"],
                            score=0.9,
                            selection_reason="hit",
                            is_seed=True,
                            columns=[RetrievedColumn("customer_id", "INTEGER", "PK", True, False)],
                        )
                    ],
                    relationships=[],
                    semantic_hits=[],
                    prompt_context="Table customers",
                )

        class _SlowSQLGen:
            def generate_sql(self, **kwargs):
                time.sleep(0.05)
                del kwargs
                return SQLGenerationResult(
                    answerable=True,
                    sql="SELECT customer_id FROM customers LIMIT 2",
                    explanation="Lists customers.",
                )

        class _OkExec:
            def execute(self, validated):
                return type(
                    "Res",
                    (),
                    {
                        "success": True,
                        "sql": validated.validated_sql,
                        "columns": ["customer_id"],
                        "rows": [{"customer_id": 1}],
                        "row_count": 1,
                        "duration_ms": 1.0,
                        "truncated": False,
                        "error": None,
                    },
                )()

        class _OkAns:
            def generate_answer(self, **kwargs):
                return AnswerGenerationResult(answer=f"Answer for: {kwargs['question']}")

        store = InMemoryConversationStore()
        conc_svc = EcommerceRAGService(
            retriever=_ConcurrentRetriever(),
            sql_generator=_SlowSQLGen(),
            answer_generator=_OkAns(),
            sql_validator=SQLValidator(schema_path=DEFAULT_SCHEMA_JSON_PATH, validate_via_db=False),
            sql_executor=_OkExec(),
            conversation_store=store,
            checkpointer=InMemorySaver(),
        )
        sid, _ = store.ensure_session(None)
        thread = store.create_thread(sid, title="Concurrent Thread")
        from api.schemas import ChatRequest

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(conc_svc.chat, ChatRequest(question="First question", thread_id=thread.thread_id), session_id=sid)
            f2 = pool.submit(conc_svc.chat, ChatRequest(question="Second question", thread_id=thread.thread_id), session_id=sid)
            r1 = f1.result(timeout=10)
            r2 = f2.result(timeout=10)

        self.assertTrue(r1.answerable and r2.answerable)
        saved_msgs = store.get_thread_messages(sid, thread.thread_id)
        self.assertEqual([m.role for m in saved_msgs], ["user", "assistant", "user", "assistant"])
        # Assistant answers must strictly correspond to their preceding user prompt (no interleaving)
        self.assertIn(saved_msgs[0].content, saved_msgs[1].content)
        self.assertIn(saved_msgs[2].content, saved_msgs[3].content)


class FrontendAndDeploymentAuditTests(unittest.TestCase):
    def test_frontend_api_and_app_contracts(self) -> None:
        api_js = (PROJECT_ROOT / "frontend" / "src" / "api.js").read_text(encoding="utf-8")
        app_jsx = (PROJECT_ROOT / "frontend" / "src" / "App.jsx").read_text(encoding="utf-8")

        self.assertIn('credentials: "include"', api_js)
        self.assertIn("import.meta.env.VITE_API_BASE_URL", api_js)
        self.assertIn("import.meta.env.DEV", api_js)
        self.assertNotIn("localStorage", api_js)
        self.assertNotIn("sessionStorage", api_js)
        self.assertNotIn("localStorage", app_jsx)
        self.assertNotIn("sessionStorage", app_jsx)
        self.assertIn("newChatInFlightRef", app_jsx)
        self.assertIn("activeThreadRef", app_jsx)
        self.assertIn("sendInFlightRef", app_jsx)
        self.assertIn("deletedThreadIdsRef", app_jsx)
        self.assertIn("sendingThreadId", app_jsx)
        self.assertIn("ErrorBoundary", app_jsx)
        self.assertTrue((PROJECT_ROOT / "frontend" / "src" / "components" / "ErrorBoundary.jsx").exists())

    def test_render_and_vercel_configs_are_valid_and_secret_free(self) -> None:
        render_cfg = yaml.safe_load((PROJECT_ROOT / "render.yaml").read_text(encoding="utf-8"))
        svc_cfg = render_cfg["services"][0]
        self.assertEqual(svc_cfg["healthCheckPath"], "/api/health")
        self.assertIn("$PORT", svc_cfg["startCommand"])
        env_map = {item["key"]: item for item in svc_cfg["envVars"]}
        self.assertEqual(env_map["COOKIE_SAMESITE"]["value"], "none")
        self.assertEqual(env_map["COOKIE_SECURE"]["value"], "true")
        self.assertEqual(env_map["APP_ENV"]["value"], "production")
        self.assertEqual(env_map["POSTGRES_SSLMODE"]["value"], "require")

        vercel_cfg = json.loads((PROJECT_ROOT / "frontend" / "vercel.json").read_text(encoding="utf-8"))
        self.assertEqual(vercel_cfg["outputDirectory"], "dist")
        self.assertEqual(vercel_cfg["buildCommand"], "npm run build")
        self.assertEqual(vercel_cfg["rewrites"][0]["destination"], "/index.html")


if __name__ == "__main__":
    unittest.main()

