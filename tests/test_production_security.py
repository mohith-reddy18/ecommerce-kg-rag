"""Comprehensive production security, AST SQL guard, auth, tool-calling, and middleware tests."""

from __future__ import annotations

import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from api.app import create_app
from api.auth import (
    PersonaAuthorizationError,
    authorize_persona,
    resolve_authorized_persona_ids,
    resolve_request_principal,
)
from api.config import AppSettings
from api.middleware import ProductionSecurityMiddleware, SlidingWindowRateLimiter
from api.observability import sanitize_log_fields
from api.schemas import ChatRequest
from api.service import EcommerceRAGService
from db.schema_extractor import DEFAULT_SCHEMA_JSON_PATH
from nl2sql.answer_generator import AnswerGenerationResult
from nl2sql.sql_generator import SQLGenerationResult
from persistence.conversation_store import InMemoryConversationStore
from persistence.session_cookies import CookieSettings
from personas_core.registry import PersonaConfigError, PersonaRegistry
from personas_core.skill_selector import RoleSkillSelector, SkillNameInput, SkillSelectionResult
from retrieval.hybrid_retriever import RetrievalResult, RetrievedColumn, RetrievedTable, SemanticHit
from sql_guard.validator import SQLValidationError, SQLValidator


class ProductionSecurityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.registry = PersonaRegistry()
        cls.validator = SQLValidator(
            schema_path=DEFAULT_SCHEMA_JSON_PATH,
            max_rows=50,
            validate_via_db=False,
        )

    def _make_settings(self) -> AppSettings:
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

    def _make_stub_service(self, *, skill_selector=None) -> EcommerceRAGService:
        def _fake_retrieve(question, allowed_tables=None, **kw):
            del kw
            tbl = "products" if (allowed_tables and "customers" not in allowed_tables) else "customers"
            return RetrievalResult(
                question=question,
                tables=[
                    RetrievedTable(
                        table_name=tbl,
                        description=f"{tbl} table",
                        primary_keys=["product_id" if tbl == "products" else "customer_id"],
                        score=0.9,
                        selection_reason="Semantic match",
                        is_seed=True,
                        columns=[
                            RetrievedColumn(
                                "product_id" if tbl == "products" else "customer_id",
                                "INTEGER",
                                "PK",
                                True,
                                False,
                            ),
                            RetrievedColumn(
                                "name" if tbl == "products" else "first_name",
                                "TEXT",
                                "Name",
                                False,
                                False,
                            ),
                        ],
                    )
                ],
                relationships=[],
                semantic_hits=[SemanticHit(f"table:{tbl}", "table", tbl, None, 0.9, tbl)],
                prompt_context=f"Table {tbl}",
            )

        def _fake_sql(question, retrieval_result, **kw):
            del question, kw
            tbl = retrieval_result.tables[0].table_name
            col = "name" if tbl == "products" else "first_name"
            return SQLGenerationResult(
                answerable=True,
                sql=f"SELECT {col} FROM {tbl} LIMIT 3",
                explanation=f"Read {tbl}.",
            )

        return EcommerceRAGService(
            settings=self._make_settings(),
            retriever=SimpleNamespace(retrieve=_fake_retrieve),
            sql_generator=SimpleNamespace(generate_sql=_fake_sql),
            answer_generator=SimpleNamespace(
                generate_answer=lambda **kw: AnswerGenerationResult(answer="OK")
            ),
            sql_validator=self.validator,
            sql_executor=SimpleNamespace(
                execute=lambda validated: MagicMock(
                    success=True,
                    sql=validated.validated_sql,
                    columns=["name"],
                    rows=[{"name": "Row1"}],
                    row_count=1,
                    duration_ms=1.5,
                    truncated=False,
                    error=None,
                )
            ),
            conversation_store=InMemoryConversationStore(),
            checkpointer=InMemorySaver(),
            persona_registry=self.registry,
            skill_selector=skill_selector
            or SimpleNamespace(select_skills=lambda **kw: SkillSelectionResult()),
        )

    def test_deny_by_default_persona_authorization_in_production(self) -> None:
        with patch.dict("os.environ", {"APP_ENV": "production"}, clear=False):
            os_env = {
                "APP_ENV": "production",
                "ALLOW_PERSONA_SWITCHING": "",
                "AUTHORIZED_PERSONAS": "",
                "RBAC_ALLOWED_TABLES": "",
            }
            with patch.dict("os.environ", os_env):
                self.assertEqual(resolve_authorized_persona_ids(self.registry), frozenset({"products"}))
                svc = self._make_stub_service()
                app = create_app(
                    service=svc,
                    cookie_settings=CookieSettings("rag_sid", "unit-secret-key-12345", False, "lax", 3600),
                )
                client = TestClient(app)

                p_res = client.get("/api/personas")
                self.assertEqual(p_res.status_code, 200)
                self.assertEqual([p["id"] for p in p_res.json()["personas"]], ["products"])
                self.assertEqual(p_res.json()["default_persona_id"], "products")

                # Privilege escalation attempt via frontend persona field (or legacy 'admin') is blocked with 403.
                esc = client.post("/api/chat", json={"question": "Show emails", "persona": "overall_bi"})
                self.assertEqual(esc.status_code, 403)
                esc_legacy = client.post("/api/chat", json={"question": "Show emails", "persona": "admin"})
                self.assertEqual(esc_legacy.status_code, 403)

                ok = client.post("/api/chat", json={"question": "Show products", "persona": "products"})
                self.assertEqual(ok.status_code, 200)
                self.assertEqual(ok.json()["persona"], "products")

            with patch.dict("os.environ", {"AUTHORIZED_PERSONAS": "products,sales", "ALLOW_PERSONA_SWITCHING": ""}):
                principal = resolve_request_principal("sid-1", self.registry)
                self.assertEqual(principal.authorized_personas, frozenset({"products", "sales"}))
                with self.assertRaises(PersonaAuthorizationError):
                    authorize_persona(principal, "overall_bi", self.registry)

    def test_pydantic_yaml_registry_rejects_malformed_duplicate_and_oversized_configs(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            s_dir = root / "skills"
            p_dir = root / "personas"
            s_dir.mkdir()
            p_dir.mkdir()

            # Oversized instructions
            (s_dir / "big.yaml").write_text(
                f"id: big_skill\nname: big_skill\ndescription: Short\ninstructions: {'x' * 1600}\n",
                encoding="utf-8",
            )
            (p_dir / "a.yaml").write_text(
                "id: alpha\nname: Alpha\ndescription: Test\nallowed_tables: [products]\nskills: [big_skill]\n",
                encoding="utf-8",
            )
            with self.assertRaises(PersonaConfigError):
                PersonaRegistry(personas_dir=p_dir, skills_dir=s_dir)

            # Unknown extra key (extra='forbid')
            (s_dir / "big.yaml").write_text(
                "id: ok_skill\nname: ok_skill\ndescription: Short\ninstructions: Valid\nextra_field: evil\n",
                encoding="utf-8",
            )
            with self.assertRaises(PersonaConfigError):
                PersonaRegistry(personas_dir=p_dir, skills_dir=s_dir)

            # Duplicate skill id
            (s_dir / "big.yaml").write_text(
                "id: dup_skill\nname: dup_skill\ndescription: One\ninstructions: Valid\n",
                encoding="utf-8",
            )
            (s_dir / "dup2.yaml").write_text(
                "id: dup_skill\nname: dup_skill\ndescription: Two\ninstructions: Valid\n",
                encoding="utf-8",
            )
            with self.assertRaises(PersonaConfigError):
                PersonaRegistry(personas_dir=p_dir, skills_dir=s_dir)

    def test_tool_input_validation_transient_retry_and_no_permanent_retry(self) -> None:
        from pydantic import ValidationError

        with self.assertRaises(ValidationError):
            SkillNameInput(skill_name="../secret_skill")
        with self.assertRaises(ValidationError):
            SkillNameInput(skill_name="revenue_analytics; DROP TABLE orders")
        self.assertEqual(SkillNameInput(skill_name="revenue_analytics").skill_name, "revenue_analytics")

        # Transient error retries once and succeeds
        class _TransientLLM:
            def __init__(self) -> None:
                self.calls = 0

            def bind_tools(self, tools):
                del tools
                return self

            def invoke(self, messages):
                del messages
                self.calls += 1
                if self.calls == 1:
                    raise TimeoutError("transient timeout")
                return AIMessage(content="Done.", tool_calls=[])

        t_llm = _TransientLLM()
        sel_t = RoleSkillSelector(registry=self.registry, chat_model=t_llm, transient_retries=2)
        res_t = sel_t.select_skills(persona=self.registry.get_persona("sales"), question="Hi")
        self.assertFalse(res_t.fallback_used)
        self.assertEqual(t_llm.calls, 2)

        # Permanent error fails fast without retrying and falls back cleanly
        class _AuthFailLLM:
            def __init__(self) -> None:
                self.calls = 0

            def bind_tools(self, tools):
                del tools
                return self

            def invoke(self, messages):
                del messages
                self.calls += 1
                exc = RuntimeError("unauthorized")
                exc.status_code = 401  # type: ignore[attr-defined]
                raise exc

        p_llm = _AuthFailLLM()
        sel_p = RoleSkillSelector(registry=self.registry, chat_model=p_llm, transient_retries=2)
        res_p = sel_p.select_skills(persona=self.registry.get_persona("sales"), question="Hi")
        self.assertTrue(res_p.fallback_used)
        self.assertEqual(p_llm.calls, 1)

        # Malformed tool call arguments are rejected safely without crashing
        class _MalformedArgLLM:
            def __init__(self) -> None:
                self.done = False

            def bind_tools(self, tools):
                del tools
                return self

            def invoke(self, messages):
                del messages
                if not self.done:
                    self.done = True
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "load_skill", "args": {"skill_name": "../bad!!"}, "id": "c1"}
                        ],
                    )
                return AIMessage(content="Done.", tool_calls=[])

        sel_m = RoleSkillSelector(registry=self.registry, chat_model=_MalformedArgLLM())
        res_m = sel_m.select_skills(persona=self.registry.get_persona("products"), question="Hi")
        self.assertEqual(res_m.loaded_skills, [])
        self.assertEqual(res_m.tool_calls[0]["status"], "invalid_args")

    def test_ast_sql_validator_nested_subqueries_wildcards_correlated_and_union_attacks(self) -> None:
        sales = self.registry.get_persona("sales")
        products = self.registry.get_persona("products")
        public_only = frozenset({"categories", "products", "reviews", "coupons"})

        # Nested subquery leaking blocked column must be rejected
        nested_attacks = [
            "SELECT first_name FROM (SELECT email, first_name FROM customers) sub",
            "SELECT sub.first_name FROM (SELECT c.* FROM customers c) sub",
            "SELECT c.first_name FROM customers c UNION SELECT email FROM customers",
            "SELECT * FROM customers",
        ]
        for bad_sql in nested_attacks:
            with self.subTest(bad_sql=bad_sql):
                with self.assertRaises(SQLValidationError):
                    self.validator.validate(
                        bad_sql,
                        allowed_tables=sales.allowed_tables | {"customers"},
                        blocked_columns=sales.blocked_columns,
                        role_name=sales.name,
                    )

        # Cross-role nested subquery inside restricted public catalog scope must be rejected
        with self.assertRaises(SQLValidationError):
            self.validator.validate(
                "SELECT p.name FROM products p WHERE p.product_id IN (SELECT product_id FROM order_items)",
                allowed_tables=public_only,
                blocked_columns=products.blocked_columns,
                role_name=products.name,
            )

        # Valid correlated EXISTS + COUNT(*) + aliased CTE pass cleanly
        ok_corr = self.validator.validate(
            "SELECT p.name FROM products p "
            "WHERE EXISTS (SELECT 1 FROM reviews r WHERE r.product_id = p.product_id)",
            allowed_tables=public_only,
            blocked_columns=products.blocked_columns,
            role_name=products.name,
        )
        self.assertEqual(ok_corr.referenced_tables, ["products", "reviews"])

        ok_cnt = self.validator.validate(
            "SELECT COUNT(*) AS cnt FROM products p",
            allowed_tables=public_only,
            blocked_columns=products.blocked_columns,
            role_name=products.name,
        )
        self.assertEqual(ok_cnt.referenced_tables, ["products"])

    def test_concurrent_requests_with_different_personas_stay_isolated(self) -> None:
        svc = self._make_stub_service()
        store = svc._get_conversation_store()
        sid, _ = store.ensure_session(None)
        t_prod = store.create_thread(sid, title="Products Thread")
        t_bi = store.create_thread(sid, title="BI Thread")
        p_prod = resolve_request_principal(
            sid,
            self.registry,
            authorized_personas=frozenset({"products"}),
            allowed_tables=frozenset({"categories", "products", "reviews", "coupons"}),
        )
        p_bi = resolve_request_principal(
            sid,
            self.registry,
            authorized_personas=frozenset({"overall_bi"}),
            allowed_tables=None,
        )

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(
                svc.chat,
                ChatRequest(question="Show products", thread_id=t_prod.thread_id, persona="products"),
                session_id=sid,
                principal=p_prod,
            )
            f2 = pool.submit(
                svc.chat,
                ChatRequest(question="Show customers", thread_id=t_bi.thread_id, persona="overall_bi"),
                session_id=sid,
                principal=p_bi,
            )
            r1 = f1.result(timeout=10)
            r2 = f2.result(timeout=10)

        self.assertEqual(r1.persona, "products")
        self.assertEqual(r2.persona, "overall_bi")
        self.assertEqual(r1.retrieved_tables[0].table_name, "products")
        self.assertEqual(r2.retrieved_tables[0].table_name, "customers")

    def test_security_headers_correlation_id_body_limit_rate_limit_and_log_redaction(self) -> None:
        redacted = sanitize_log_fields(
            {
                "event": "test",
                "api_key": "gsk_secret",
                "password": "pw",
                "cookie": "rag_sid=abc",
                "email": "user@example.com",
                "duration_ms": 12.3,
            }
        )
        self.assertEqual(redacted["api_key"], "[REDACTED]")
        self.assertEqual(redacted["password"], "[REDACTED]")
        self.assertEqual(redacted["cookie"], "[REDACTED]")
        self.assertEqual(redacted["email"], "[REDACTED]")
        self.assertEqual(redacted["duration_ms"], 12.3)

        limiter = SlidingWindowRateLimiter()
        self.assertTrue(limiter.allow("chat:k", limit=1, window_seconds=60)[0])
        self.assertFalse(limiter.allow("chat:k", limit=1, window_seconds=60)[0])

        with patch.dict(
            "os.environ",
            {
                "APP_ENV": "development",
                "RATE_LIMIT_CHAT_PER_MINUTE": "2",
                "MAX_REQUEST_BODY_BYTES": "2048",
            },
        ):
            svc = self._make_stub_service()
            app = create_app(
                service=svc,
                cookie_settings=CookieSettings("rag_sid", "unit-secret-key-12345", False, "lax", 3600),
            )
            client = TestClient(app)

            h = client.get("/api/health", headers={"X-Request-ID": "req-abc-123"})
            self.assertEqual(h.headers.get("x-request-id"), "req-abc-123")
            self.assertEqual(h.headers.get("x-content-type-options"), "nosniff")
            self.assertEqual(h.headers.get("x-frame-options"), "DENY")
            self.assertEqual(h.headers.get("cache-control"), "no-store")

            # Oversized body rejected with HTTP 413
            big = client.post(
                "/api/chat",
                content='{"question": "' + ("a" * 3000) + '"}',
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(big.status_code, 413)

            # Rate limit kicks in on 3rd request within window
            self.assertEqual(client.post("/api/chat", json={"question": "one"}).status_code, 200)
            self.assertEqual(client.post("/api/chat", json={"question": "two"}).status_code, 200)
            limited = client.post("/api/chat", json={"question": "three"})
            self.assertEqual(limited.status_code, 429)
            self.assertIn("retry-after", {k.lower() for k in limited.headers.keys()})


if __name__ == "__main__":
    unittest.main()

