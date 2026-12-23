"""Tests for domain-based personas, cross-domain progressive skill disclosure, legacy aliases, and RBAC."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from api.app import create_app
from api.auth import compute_effective_permissions, resolve_request_principal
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


class _MultiSkillToolChatModel:
    """Simulates ChatGroq.bind_tools: round 1 calls list_role_skills, round 2 loads 1+ skills."""

    def __init__(self, target_skills: list[str], *, fail: bool = False) -> None:
        self.target_skills = target_skills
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
                    "args": {"skill_name": sk},
                    "id": f"call_2_{idx}",
                }
                for idx, sk in enumerate(self.target_skills)
            ],
        )


class DomainPersonaAndSkillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.registry = PersonaRegistry()
        cls.validator = SQLValidator(
            schema_path=DEFAULT_SCHEMA_JSON_PATH,
            max_rows=50,
            validate_via_db=False,
        )

    def test_six_domain_personas_default_overall_bi_and_legacy_aliases(self) -> None:
        personas = self.registry.list_personas()
        ids = [p.id for p in personas]
        self.assertEqual(self.registry.default_persona_id, "overall_bi")
        self.assertEqual(ids[0], "overall_bi")
        self.assertEqual(
            set(ids),
            {"overall_bi", "sales", "customers", "inventory", "products", "marketing"},
        )

        # Legacy persona IDs map cleanly without breaking existing conversations
        self.assertEqual(self.registry.get_persona("admin").id, "overall_bi")
        self.assertEqual(self.registry.get_persona("support").id, "customers")
        self.assertEqual(self.registry.get_persona("inventory_ops").id, "inventory")
        self.assertEqual(self.registry.get_persona("customer").id, "products")

        with self.assertRaises(PersonaNotFoundError):
            self.registry.get_persona("nonexistent_role")

        # Specialized personas cannot load skills from unrelated domains
        self.assertIsNone(self.registry.load_role_skill("products", "supplier_health"))
        self.assertIsNotNone(self.registry.load_role_skill("products", "catalog_hierarchy"))

        # Overall Business Intelligence spans all 5 domains and all 15 reusable skills
        overall = self.registry.get_persona("overall_bi")
        self.assertEqual(set(overall.domains), {"sales", "customers", "inventory", "products", "marketing"})
        self.assertEqual(len(overall.skills), 15)

        # Behavioral prompt profiles differ meaningfully per persona
        sales_profile = self.registry.get_persona("sales").to_prompt_profile(mode="answer")
        inv_profile = self.registry.get_persona("inventory").to_prompt_profile(mode="answer")
        bi_profile = overall.to_prompt_profile(mode="answer")
        self.assertIn("revenue", sales_profile.lower())
        self.assertIn("stock", inv_profile.lower())
        self.assertIn("cross-domain", bi_profile.lower())
        self.assertNotEqual(sales_profile, inv_profile)

        # Role-scoped tools reject cross-domain skill loads cleanly and return domain tags
        _tools, tool_map = build_role_skill_tools(self.registry, "marketing")
        index_items = json.loads(tool_map["list_role_skills"].invoke({}))
        self.assertTrue(all("domain" in item for item in index_items))
        self.assertEqual(
            {item["name"] for item in index_items},
            {"promotion_audit", "active_offers", "cart_conversion", "revenue_analytics"},
        )
        denied = json.loads(tool_map["load_skill"].invoke({"skill_name": "inventory_risk"}))
        self.assertIn("error", denied)

    def test_cross_domain_skill_selection_sends_only_persona_metadata_up_front(self) -> None:
        overall = self.registry.get_persona("overall_bi")
        fake_llm = _MultiSkillToolChatModel(
            target_skills=["revenue_analytics", "inventory_risk", "promotion_audit"]
        )
        selector = RoleSkillSelector(registry=self.registry, chat_model=fake_llm)

        result = selector.select_skills(
            persona=overall,
            question="Why is revenue declining?",
        )
        self.assertFalse(result.fallback_used)
        self.assertEqual(
            result.loaded_skills,
            ["revenue_analytics", "inventory_risk", "promotion_audit"],
        )
        self.assertIn("order_items.line_total", result.loaded_instructions)
        self.assertIn("quantity_on_hand", result.loaded_instructions)
        self.assertIn("discount_applied", result.loaded_instructions)

        # Verify initial prompt contains ONLY persona name & description (no skills up front!)
        initial_sys = fake_llm.seen_prompts[0][0].content
        self.assertIn(overall.name, initial_sys)
        self.assertIn(overall.description, initial_sys)
        for sk_name in overall.skills:
            self.assertNotIn(sk_name, initial_sys)

        # Graceful fallback when tool-calling errors out
        failing_selector = RoleSkillSelector(
            registry=self.registry,
            chat_model=_MultiSkillToolChatModel(["revenue_analytics"], fail=True),
        )
        fallback = failing_selector.select_skills(persona=overall, question="Show revenue")
        self.assertTrue(fallback.fallback_used)
        self.assertEqual(fallback.loaded_skills, [])

    def test_rbac_remains_separate_even_when_using_overall_bi(self) -> None:
        overall = self.registry.get_persona("overall_bi")
        sales = self.registry.get_persona("sales")
        products = self.registry.get_persona("products")

        # Caller restricted by RBAC to public catalog tables CANNOT escalate via overall_bi
        restricted_principal = resolve_request_principal(
            "sid-restricted",
            self.registry,
            authorized_personas=frozenset({"overall_bi", "products"}),
            allowed_tables=frozenset({"categories", "products", "reviews", "coupons"}),
            blocked_columns=frozenset({"customers.email", "customers.phone"}),
        )
        eff_tables, eff_blocked = compute_effective_permissions(restricted_principal, overall)
        self.assertEqual(eff_tables, frozenset({"categories", "products", "reviews", "coupons"}))
        self.assertIn("customers.email", eff_blocked)

        # SQL validator blocks private table even under overall_bi when RBAC restricts it
        with self.assertRaises(SQLValidationError):
            self.validator.validate(
                "SELECT order_id, total_amount FROM orders",
                allowed_tables=eff_tables,
                blocked_columns=eff_blocked,
                role_name=overall.name,
            )

        # Sales cannot access customer PII columns or wildcard SELECT *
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

        # Products domain query succeeds cleanly
        ok = self.validator.validate(
            "SELECT p.name, p.price FROM products p JOIN categories c ON p.category_id = c.category_id LIMIT 5",
            allowed_tables=products.allowed_tables,
            blocked_columns=products.blocked_columns,
            role_name=products.name,
        )
        self.assertEqual(ok.referenced_tables, ["categories", "products"])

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
        retriever = HybridRetriever(embedder=fake_embedder, vector_store=fake_vs)
        res = retriever.retrieve(
            "List customer emails",
            allowed_tables=frozenset({"categories", "products", "reviews", "coupons"}),
            blocked_columns=frozenset({"customers.email"}),
        )
        self.assertEqual(res.tables, [])
        self.assertEqual(res.relationships, [])

    def test_api_personas_endpoint_profiles_and_legacy_chat_persona(self) -> None:
        seen_profiles: list[str] = []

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

        def _fake_sql(**kw):
            seen_profiles.append(kw.get("persona_profile") or "")
            return SQLGenerationResult(
                answerable=True,
                sql="SELECT product_id, name FROM products WHERE is_active = 1 LIMIT 3",
                explanation="Public active products.",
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
            chat_model=_MultiSkillToolChatModel(target_skills=["product_discovery"]),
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
            sql_generator=SimpleNamespace(generate_sql=_fake_sql),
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
        self.assertEqual(p_body["default_persona_id"], "overall_bi")
        self.assertEqual(len(p_body["personas"]), 6)

        bad_res = client.post("/api/chat", json={"question": "Hi", "persona": "hacker"})
        self.assertEqual(bad_res.status_code, 400)

        # Legacy persona 'customer' resolves transparently to 'products'
        chat_res = client.post(
            "/api/chat",
            json={"question": "Show active products", "persona": "customer"},
        )
        self.assertEqual(chat_res.status_code, 200)
        c_body = chat_res.json()
        self.assertEqual(c_body["persona"], "products")
        self.assertEqual(c_body["persona_name"], "Product Intelligence")
        self.assertEqual(c_body["persona_domains"], ["products"])
        self.assertEqual(c_body["loaded_skills"], ["product_discovery"])
        self.assertTrue(any("Product Intelligence" in p for p in seen_profiles))


if __name__ == "__main__":
    unittest.main()
