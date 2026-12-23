"""Tests for YAML personas, progressive tool-calling skill selection, RBAC SQL guard, and API."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from api.app import create_app
from api.config import AppSettings
from api.service import EcommerceRAGService
from db.schema_extractor import DEFAULT_SCHEMA_JSON_PATH
from nl2sql.answer_generator import AnswerGenerationResult
from nl2sql.sql_generator import SQLGenerationResult
from persistence.conversation_store import InMemoryConversationStore
from persistence.session_cookies import CookieSettings
from personas_core.registry import PersonaNotFoundError, PersonaRegistry
from personas_core.skill_selector import RoleSkillSelector, build_role_skill_tools
from retrieval.hybrid_retriever import (
    HybridRetriever,
    RetrievalResult,
    RetrievedColumn,
    RetrievedTable,
    SemanticHit,
)
from sql_guard.validator import SQLValidationError, SQLValidator


class _TwoRoundToolChatModel:
    """Simulates ChatGroq.bind_tools: round 1 calls list_role_skills, round 2 calls load_skill."""

    def __init__(self, target_skill: str, *, fail: bool = False) -> None:
        self.target_skill = target_skill
        self.fail = fail
        self.bound_tools = []
        self.seen_prompts: list[list] = []
        self._round = 0

    def bind_tools(self, tools):
        self.bound_tools = list(tools)
        return self

    def invoke(self, messages):
        self.seen_prompts.append(list(messages))
        if self.fail:
            raise RuntimeError("Simulated Groq tool error")
        self._round += 1
        if self._round == 1:
            return AIMessage(
                content="",
                tool_calls=[{"name": "list_role_skills", "args": {}, "id": "call_1"}],
            )
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "load_skill",
                    "args": {"skill_name": self.target_skill},
                    "id": "call_2",
                }
            ],
        )


class PersonaAndSkillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.registry = PersonaRegistry()
        cls.validator = SQLValidator(
            schema_path=DEFAULT_SCHEMA_JSON_PATH,
            max_rows=50,
            validate_via_db=False,
        )

    def test_yaml_registry_loads_five_personas_and_enforces_skill_ownership(self) -> None:
        personas = self.registry.list_personas()
        ids = [p.id for p in personas]
        self.assertEqual(self.registry.default_persona_id, "admin")
        self.assertEqual(ids[0], "admin")
        self.assertEqual(set(ids), {"admin", "sales", "inventory_ops", "support", "customer"})

        with self.assertRaises(PersonaNotFoundError):
            self.registry.get_persona("nonexistent_role")

        # Customer role cannot access Sales/Admin skills
        self.assertIsNone(self.registry.load_role_skill("customer", "revenue_analytics"))
        self.assertIsNotNone(self.registry.load_role_skill("customer", "active_offers"))

        # Role-scoped tools reject cross-role skill loads cleanly
        _tools, tool_map = build_role_skill_tools(self.registry, "customer")
        index_items = json.loads(tool_map["list_role_skills"].invoke({}))
        self.assertEqual(
            {item["name"] for item in index_items},
            {"product_discovery", "review_summary", "active_offers"},
        )
        denied = json.loads(tool_map["load_skill"].invoke({"skill_name": "revenue_analytics"}))
        self.assertIn("error", denied)

    def test_skill_selector_sends_only_role_metadata_and_loads_skills_via_tools(self) -> None:
        sales = self.registry.get_persona("sales")
        fake_llm = _TwoRoundToolChatModel(target_skill="revenue_analytics")
        selector = RoleSkillSelector(registry=self.registry, chat_model=fake_llm)

        result = selector.select_skills(
            persona=sales,
            question="Show revenue by category",
        )
        self.assertFalse(result.fallback_used)
        self.assertEqual(result.loaded_skills, ["revenue_analytics"])
        self.assertIn("order_items.line_total", result.loaded_instructions)
        self.assertEqual(
            [c["tool"] for c in result.tool_calls],
            ["list_role_skills", "load_skill"],
        )

        # Verify initial system prompt contains ONLY role name & description (no skills up front!)
        initial_sys = fake_llm.seen_prompts[0][0].content
        self.assertIn(sales.name, initial_sys)
        self.assertIn(sales.description, initial_sys)
        for sk_name in sales.skills:
            self.assertNotIn(sk_name, initial_sys)

        # Graceful fallback when tool-calling errors out
        failing_selector = RoleSkillSelector(
            registry=self.registry,
            chat_model=_TwoRoundToolChatModel("revenue_analytics", fail=True),
        )
        fallback = failing_selector.select_skills(persona=sales, question="Show revenue")
        self.assertTrue(fallback.fallback_used)
        self.assertEqual(fallback.loaded_skills, [])

    def test_sql_validator_enforces_persona_allowed_tables_and_blocked_columns(self) -> None:
        customer = self.registry.get_persona("customer")
        sales = self.registry.get_persona("sales")
        admin = self.registry.get_persona("admin")

        # Customer allowed on public catalog
        ok = self.validator.validate(
            "SELECT p.name, p.price FROM products p JOIN categories c ON p.category_id = c.category_id LIMIT 5",
            allowed_tables=customer.allowed_tables,
            blocked_columns=customer.blocked_columns,
            role_name=customer.name,
        )
        self.assertEqual(ok.referenced_tables, ["categories", "products"])

        # Customer blocked from private tables
        for bad_sql in (
            "SELECT email FROM customers",
            "SELECT order_id, total_amount FROM orders",
            "SELECT * FROM suppliers",
        ):
            with self.assertRaises(SQLValidationError):
                self.validator.validate(
                    bad_sql,
                    allowed_tables=customer.allowed_tables,
                    blocked_columns=customer.blocked_columns,
                    role_name=customer.name,
                )

        # Sales blocked from customer PII columns and wildcard SELECT *
        with self.assertRaises(SQLValidationError):
            self.validator.validate(
                "SELECT email FROM customers",
                allowed_tables=sales.allowed_tables | {"customers"},
                blocked_columns=sales.blocked_columns,
                role_name=sales.name,
            )
        with self.assertRaises(SQLValidationError):
            self.validator.validate(
                "SELECT * FROM customers",
                allowed_tables=sales.allowed_tables | {"customers"},
                blocked_columns=sales.blocked_columns,
                role_name=sales.name,
            )

        # Admin still allowed on all 15 tables
        ok_admin = self.validator.validate(
            "SELECT email FROM customers LIMIT 3",
            allowed_tables=admin.allowed_tables,
            blocked_columns=admin.blocked_columns,
            role_name=admin.name,
        )
        self.assertEqual(ok_admin.referenced_tables, ["customers"])

    def test_hybrid_retriever_filters_out_disallowed_tables_without_crashing(self) -> None:
        fake_embedder = SimpleNamespace(
            model_name="stub",
            embedding_dimension=3,
            embed_texts=lambda texts: [[0.1, 0.2, 0.3] for _ in texts],
        )
        fake_vs = SimpleNamespace(
            query_similar_tables=lambda vec, top_k=5: [
                {"doc_id": "table:customers", "document_type": "table", "table_name": "customers", "similarity": 0.9, "description": "Customers"},
            ],
            query_similar_columns=lambda vec, top_k=8: [
                {"doc_id": "column:customers.email", "document_type": "column", "table_name": "customers", "column_name": "email", "similarity": 0.88, "description": "Email"},
            ],
        )
        customer = self.registry.get_persona("customer")
        retriever = HybridRetriever(embedder=fake_embedder, vector_store=fake_vs)
        res = retriever.retrieve(
            "List customer emails",
            allowed_tables=customer.allowed_tables,
            blocked_columns=customer.blocked_columns,
        )
        self.assertEqual(res.tables, [])
        self.assertEqual(res.relationships, [])

    def test_api_personas_endpoint_and_chat_persona_metadata(self) -> None:
        fake_retriever = SimpleNamespace(
            retrieve=lambda question, **kw: RetrievalResult(
                question=question,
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
                            RetrievedColumn("is_active", "INTEGER", "Active flag", False, False),
                        ],
                    )
                ],
                relationships=[],
                semantic_hits=[
                    SemanticHit("table:products", "table", "products", None, 0.9, "Catalog products.")
                ],
                prompt_context="Table products",
            )
        )
        fake_sql_gen = SimpleNamespace(
            generate_sql=lambda **kw: SQLGenerationResult(
                answerable=True,
                sql="SELECT product_id, name FROM products WHERE is_active = 1 LIMIT 3",
                explanation="Public active products.",
            )
        )
        fake_ans_gen = SimpleNamespace(
            generate_answer=lambda **kw: AnswerGenerationResult(answer="Found 1 active product.")
        )
        fake_executor = SimpleNamespace(
            execute=lambda validated: MagicMock(
                success=True,
                sql=validated.validated_sql,
                columns=["product_id", "name"],
                rows=[{"product_id": 1, "name": "ApexBook 14"}],
                row_count=1,
                duration_ms=3.0,
                truncated=False,
                error=None,
            )
        )
        fake_selector = RoleSkillSelector(
            registry=self.registry,
            chat_model=_TwoRoundToolChatModel(target_skill="product_discovery"),
        )
        svc = EcommerceRAGService(
            settings=AppSettings(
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
            ),
            retriever=fake_retriever,
            sql_generator=fake_sql_gen,
            answer_generator=fake_ans_gen,
            sql_validator=self.validator,
            sql_executor=fake_executor,
            conversation_store=InMemoryConversationStore(),
            checkpointer=InMemorySaver(),
            persona_registry=self.registry,
            skill_selector=fake_selector,
        )
        app = create_app(
            service=svc,
            cookie_settings=CookieSettings(
                cookie_name="rag_sid",
                secret_key="unit-test-secret-key-12345",
                secure=False,
                samesite="lax",
                max_age_seconds=3600,
            ),
        )
        client = TestClient(app)

        p_res = client.get("/api/personas")
        self.assertEqual(p_res.status_code, 200)
        p_body = p_res.json()
        self.assertEqual(p_body["default_persona_id"], "admin")
        self.assertEqual(len(p_body["personas"]), 5)

        bad_res = client.post("/api/chat", json={"question": "Hi", "persona": "hacker"})
        self.assertEqual(bad_res.status_code, 400)

        chat_res = client.post(
            "/api/chat",
            json={"question": "Show active products", "persona": "customer"},
        )
        self.assertEqual(chat_res.status_code, 200)
        c_body = chat_res.json()
        self.assertEqual(c_body["persona"], "customer")
        self.assertEqual(c_body["persona_name"], "Customer")
        self.assertEqual(c_body["loaded_skills"], ["product_discovery"])
        self.assertEqual(
            [tc["tool"] for tc in c_body["skill_tool_calls"]],
            ["list_role_skills", "load_skill"],
        )


if __name__ == "__main__":
    unittest.main()

