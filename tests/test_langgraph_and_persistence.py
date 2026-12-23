"""Unit and integration tests for LangChain ChatGroq, LangGraph workflow, cookies, and PG persistence."""

from __future__ import annotations

import unittest
import uuid
from unittest.mock import MagicMock

from langgraph.checkpoint.memory import InMemorySaver

from db.pg_connection import PostgresConfigError, PostgresPoolManager, load_postgres_config
from db.schema_extractor import DEFAULT_SCHEMA_JSON_PATH
from nl2sql.answer_generator import AnswerGenerationResult
from nl2sql.sql_generator import GroqSQLGenerator, SQLGenerationResult
from orchestration.checkpointer import PostgresCheckpointManager
from orchestration.state import build_initial_turn_state
from orchestration.workflow import EcommerceRAGWorkflow
from persistence.conversation_store import InMemoryConversationStore, ThreadNotFoundError
from persistence.session_cookies import (
    load_cookie_settings,
    sign_session_id,
    verify_session_token,
)
from retrieval.hybrid_retriever import (
    RetrievalResult,
    RetrievedColumn,
    RetrievedRelationship,
    RetrievedTable,
    SemanticHit,
)
from sql_guard.executor import ReadOnlyPostgresExecutor
from sql_guard.validator import SQLValidator


def _live_pg_ready() -> bool:
    try:
        load_postgres_config(readonly=False)
        pool = PostgresPoolManager(readonly=False)
        try:
            return pool.verify_connectivity() >= 15
        finally:
            pool.close()
    except Exception:
        return False


def _sample_retrieval(*, empty: bool = False) -> RetrievalResult:
    if empty:
        return RetrievalResult(
            question="unrelated",
            tables=[],
            relationships=[],
            semantic_hits=[],
            prompt_context="",
        )
    return RetrievalResult(
        question="customer orders",
        tables=[
            RetrievedTable(
                table_name="customers",
                description="Registered customers.",
                primary_keys=["customer_id"],
                score=0.9,
                selection_reason="Semantic match",
                is_seed=True,
                columns=[
                    RetrievedColumn("customer_id", "INTEGER", "PK", True, False),
                    RetrievedColumn("first_name", "TEXT", "First name", False, False),
                ],
            ),
            RetrievedTable(
                table_name="orders",
                description="Customer orders.",
                primary_keys=["order_id"],
                score=0.85,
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
        semantic_hits=[
            SemanticHit("table:customers", "table", "customers", None, 0.9, "Registered customers.")
        ],
        prompt_context="Table customers, Table orders",
    )


class _StubRetriever:
    def __init__(self, empty: bool = False) -> None:
        self.empty = empty

    def retrieve(self, question: str, top_k: int = 8, max_tables: int = 9):
        del question, top_k, max_tables
        return _sample_retrieval(empty=self.empty)


class _ScriptedRetryingSQLGen:
    """Produces invalid SQL on first try, valid SQL on controlled retry."""

    def __init__(self, *, always_invalid: bool = False) -> None:
        self.calls = 0
        self.feedbacks: list[str | None] = []
        self.always_invalid = always_invalid

    def generate_sql(
        self,
        question: str,
        retrieval_result: RetrievalResult,
        conversation_history=None,
        validation_feedback=None,
    ) -> SQLGenerationResult:
        del question, retrieval_result, conversation_history
        self.calls += 1
        self.feedbacks.append(validation_feedback)
        if self.always_invalid or self.calls == 1:
            return SQLGenerationResult(
                answerable=True,
                sql="SELECT c.nonexistent_col FROM customers c",
                explanation="Initial bad SQL.",
            )
        return SQLGenerationResult(
            answerable=True,
            sql="SELECT customer_id, first_name FROM customers LIMIT 5",
            explanation="Recovered SQL using valid column.",
        )


class _StubAnswerGen:
    def generate_answer(self, **kwargs) -> AnswerGenerationResult:
        return AnswerGenerationResult(answer=f"Returned {kwargs['row_count']} row(s).")


class _FakeExecutor:
    def execute(self, validated):
        return MagicMock(
            success=True,
            sql=validated.validated_sql,
            columns=["customer_id", "first_name"],
            rows=[{"customer_id": 1, "first_name": "Priya"}],
            row_count=1,
            duration_ms=2.5,
            truncated=False,
            error=None,
        )


class LangChainChatGroqTests(unittest.TestCase):
    def test_langchain_chat_groq_structured_output_and_validation_feedback(self) -> None:
        fake_structured = MagicMock()
        fake_structured.invoke.return_value = {
            "answerable": True,
            "sql": "SELECT customer_id FROM customers LIMIT 5",
            "explanation": "Lists up to 5 customer IDs.",
            "parameters": [],
            "unanswerable_reason": None,
        }
        fake_chat_model = MagicMock()
        fake_chat_model.with_structured_output.return_value = fake_structured

        gen = GroqSQLGenerator(chat_model=fake_chat_model)
        res = gen.generate_sql(
            "List 5 customer IDs",
            _sample_retrieval(),
            conversation_history=[{"role": "user", "content": "Show customers"}],
            validation_feedback="Unknown column 'bad_col' on table 'customers'.",
        )
        self.assertTrue(res.answerable)
        self.assertEqual(res.sql, "SELECT customer_id FROM customers LIMIT 5")
        fake_chat_model.with_structured_output.assert_called_once()
        msgs = fake_structured.invoke.call_args.args[0]
        self.assertIn("Previous SQL Validation Error", str(msgs[-1].content))
        self.assertEqual(msgs[1].content, "Show customers")


class LangGraphWorkflowTests(unittest.TestCase):
    def test_controlled_one_retry_regeneration_succeeds(self) -> None:
        sql_gen = _ScriptedRetryingSQLGen(always_invalid=False)
        cp = InMemorySaver()
        wf = EcommerceRAGWorkflow(
            get_retriever=lambda: _StubRetriever(),
            get_sql_generator=lambda: sql_gen,
            get_sql_validator=lambda: SQLValidator(
                schema_path=DEFAULT_SCHEMA_JSON_PATH, validate_via_db=False
            ),
            get_sql_executor=lambda: _FakeExecutor(),
            get_answer_generator=lambda: _StubAnswerGen(),
            checkpointer=cp,
        )

        tid = str(uuid.uuid4())
        final_state = wf.run(
            build_initial_turn_state(
                question="Show customers",
                thread_id=tid,
                session_id=str(uuid.uuid4()),
            ),
            thread_id=tid,
        )
        self.assertEqual(sql_gen.calls, 2)
        self.assertIsNone(sql_gen.feedbacks[0])
        self.assertIn("nonexistent_col", sql_gen.feedbacks[1] or "")
        self.assertEqual(final_state["workflow_status"], "completed")
        self.assertEqual(final_state["retry_count"], 1)
        self.assertEqual(final_state["query_results"]["row_count"], 1)
        self.assertEqual(len(final_state["citations"]), 1)
        self.assertEqual(final_state["citations"][0]["table_name"], "customers")

        # Verify checkpointer persisted state under thread_id
        saved_tuple = cp.get_tuple({"configurable": {"thread_id": tid}})
        self.assertIsNotNone(saved_tuple)

    def test_bounded_retry_prevents_infinite_loop(self) -> None:
        sql_gen = _ScriptedRetryingSQLGen(always_invalid=True)
        wf = EcommerceRAGWorkflow(
            get_retriever=lambda: _StubRetriever(),
            get_sql_generator=lambda: sql_gen,
            get_sql_validator=lambda: SQLValidator(
                schema_path=DEFAULT_SCHEMA_JSON_PATH, validate_via_db=False
            ),
            get_sql_executor=lambda: _FakeExecutor(),
            get_answer_generator=lambda: _StubAnswerGen(),
            checkpointer=InMemorySaver(),
        )
        tid = str(uuid.uuid4())
        final_state = wf.run(
            build_initial_turn_state(
                question="Show bad column",
                thread_id=tid,
                session_id=str(uuid.uuid4()),
            ),
            thread_id=tid,
        )
        self.assertEqual(sql_gen.calls, 2)  # Initial + 1 retry only
        self.assertEqual(final_state["workflow_status"], "validation_error")
        self.assertIn("validation failed", (final_state["error"] or "").lower())

    def test_expand_retrieval_retries_once_when_more_schema_found_and_stops_when_not(self) -> None:
        base_res = _sample_retrieval()
        expanded_res = RetrievalResult(
            question="expanded",
            tables=list(base_res.tables)
            + [
                RetrievedTable(
                    table_name="carts",
                    description="Shopping carts.",
                    primary_keys=["cart_id"],
                    score=0.5,
                    selection_reason="Expanded retrieval",
                    is_seed=True,
                    columns=[RetrievedColumn("cart_id", "INTEGER", "PK", True, False)],
                )
            ],
            relationships=base_res.relationships,
            semantic_hits=base_res.semantic_hits,
            prompt_context="Table customers, Table orders, Table carts",
        )

        class _ExpandingRetriever:
            def __init__(self, *, return_new: bool) -> None:
                self.calls = 0
                self.return_new = return_new

            def retrieve(self, question: str, top_k: int = 8, max_tables: int = 9):
                del question, top_k, max_tables
                self.calls += 1
                if self.calls == 1 or not self.return_new:
                    return base_res
                return expanded_res

        class _NeedsSchemaSQLGen:
            def __init__(self) -> None:
                self.calls = 0

            def generate_sql(self, question, retrieval_result, conversation_history=None, validation_feedback=None):
                del question, conversation_history, validation_feedback
                self.calls += 1
                names = {t.table_name for t in retrieval_result.tables}
                if "carts" in names:
                    return SQLGenerationResult(
                        answerable=True,
                        sql="SELECT customer_id, first_name FROM customers LIMIT 3",
                        explanation="Answered after schema expansion.",
                    )
                return SQLGenerationResult(
                    answerable=False,
                    sql=None,
                    explanation="Missing cart table.",
                    unanswerable_reason="Missing cart table.",
                    needs_more_schema=True,
                )

        # Case 1: New table found -> retries SQL once and completes
        r_ok = _ExpandingRetriever(return_new=True)
        g_ok = _NeedsSchemaSQLGen()
        wf_ok = EcommerceRAGWorkflow(
            get_retriever=lambda: r_ok,
            get_sql_generator=lambda: g_ok,
            get_sql_validator=lambda: SQLValidator(
                schema_path=DEFAULT_SCHEMA_JSON_PATH, validate_via_db=False
            ),
            get_sql_executor=lambda: _FakeExecutor(),
            get_answer_generator=lambda: _StubAnswerGen(),
            checkpointer=InMemorySaver(),
        )
        tid1 = str(uuid.uuid4())
        state1 = wf_ok.run(
            build_initial_turn_state(
                question="Show customers and carts",
                thread_id=tid1,
                session_id=str(uuid.uuid4()),
            ),
            thread_id=tid1,
        )
        self.assertEqual(r_ok.calls, 2)
        self.assertEqual(g_ok.calls, 2)
        self.assertEqual(state1["retrieval_retry_count"], 1)
        self.assertEqual(state1["workflow_status"], "completed")

        # Case 2: No new tables found -> stops without a wasted second Groq SQL call
        r_no_new = _ExpandingRetriever(return_new=False)
        g_no_new = _NeedsSchemaSQLGen()
        wf_no_new = EcommerceRAGWorkflow(
            get_retriever=lambda: r_no_new,
            get_sql_generator=lambda: g_no_new,
            get_sql_validator=lambda: SQLValidator(
                schema_path=DEFAULT_SCHEMA_JSON_PATH, validate_via_db=False
            ),
            get_sql_executor=lambda: _FakeExecutor(),
            get_answer_generator=lambda: _StubAnswerGen(),
            checkpointer=InMemorySaver(),
        )
        tid2 = str(uuid.uuid4())
        state2 = wf_no_new.run(
            build_initial_turn_state(
                question="Show customers and unknown concept",
                thread_id=tid2,
                session_id=str(uuid.uuid4()),
            ),
            thread_id=tid2,
        )
        self.assertEqual(r_no_new.calls, 2)
        self.assertEqual(g_no_new.calls, 1)
        self.assertEqual(state2["workflow_status"], "unanswerable")

    def test_insufficient_context_routes_to_unanswerable(self) -> None:
        sql_gen = _ScriptedRetryingSQLGen()
        wf = EcommerceRAGWorkflow(
            get_retriever=lambda: _StubRetriever(empty=True),
            get_sql_generator=lambda: sql_gen,
            get_sql_validator=lambda: SQLValidator(
                schema_path=DEFAULT_SCHEMA_JSON_PATH, validate_via_db=False
            ),
            get_sql_executor=lambda: _FakeExecutor(),
            get_answer_generator=lambda: _StubAnswerGen(),
            checkpointer=InMemorySaver(),
        )
        tid = str(uuid.uuid4())
        final_state = wf.run(
            build_initial_turn_state(
                question="Something impossible",
                thread_id=tid,
                session_id=str(uuid.uuid4()),
            ),
            thread_id=tid,
        )
        self.assertEqual(sql_gen.calls, 0)
        self.assertFalse(final_state["answerable"])
        self.assertEqual(final_state["workflow_status"], "unanswerable")
        self.assertEqual(final_state["citations"], [])


class CookieAndStoreIsolationTests(unittest.TestCase):
    def test_cookie_signing_tamper_detection_and_env_flags(self) -> None:
        sid = str(uuid.uuid4())
        token = sign_session_id(sid, "super-secret-test-key")
        self.assertEqual(verify_session_token(token, "super-secret-test-key"), sid)
        self.assertIsNone(verify_session_token(token + "tamper", "super-secret-test-key"))
        self.assertIsNone(verify_session_token("not-a-uuid.abc", "super-secret-test-key"))

        import os
        from unittest.mock import patch

        with patch.dict(os.environ, {"APP_ENV": "production"}, clear=False):
            prod_cfg = load_cookie_settings()
            self.assertTrue(prod_cfg.secure)
            self.assertEqual(prod_cfg.samesite, "none")
            self.assertEqual(prod_cfg.cookie_name, "rag_sid")

    def test_in_memory_conversation_store_ownership_and_idempotency(self) -> None:
        store = InMemoryConversationStore()
        s1, created1 = store.ensure_session(None)
        s2, created2 = store.ensure_session(None)
        self.assertTrue(created1 and created2)
        self.assertNotEqual(s1, s2)

        thread = store.create_thread(s1)
        store.save_turn_messages(
            session_id=s1,
            thread_id=thread.thread_id,
            user_content="Who spent the most?",
            assistant_content="Liam O'Connor.",
            assistant_metadata={"generated_sql": "SELECT 1", "citations": [{"table_name": "customers"}]},
            client_request_id="req-123",
        )
        # Retrying same client_request_id must not duplicate messages.
        store.save_turn_messages(
            session_id=s1,
            thread_id=thread.thread_id,
            user_content="Who spent the most?",
            assistant_content="Liam O'Connor.",
            assistant_metadata={"generated_sql": "SELECT 1", "citations": [{"table_name": "customers"}]},
            client_request_id="req-123",
        )
        msgs = store.get_thread_messages(s1, thread.thread_id)
        self.assertEqual(len(msgs), 2)

        # Cross-session access must be denied.
        with self.assertRaises(ThreadNotFoundError):
            store.get_thread_messages(s2, thread.thread_id)
        with self.assertRaises(ThreadNotFoundError):
            store.delete_thread(s2, thread.thread_id)


class LivePostgresMessageOrderRegressionTests(unittest.TestCase):
    @unittest.skipUnless(_live_pg_ready(), "Live PostgreSQL admin database is not configured.")
    def test_postgres_turn_ordering_and_full_metadata_even_when_assistant_uuid_is_smaller(self) -> None:
        from unittest.mock import patch
        from persistence.conversation_store import PostgresConversationStore

        pool = PostgresPoolManager(readonly=False)
        store = PostgresConversationStore(pool)
        try:
            sid, _ = store.ensure_session(None)
            thread = store.create_thread(sid, title="Ordering Regression")
            # Force user_msg_id > asst_msg_id lexicographically to reproduce the exact UUID sort bug.
            higher_user_uuid = uuid.UUID("ffffffff-ffff-4fff-8fff-ffffffffffff")
            lower_asst_uuid = uuid.UUID("00000000-0000-4000-8000-000000000001")
            expected_meta = {
                "generated_sql": "SELECT customer_id FROM customers LIMIT 5",
                "retrieved_tables": [{"table_name": "customers"}],
                "relevant_relationships": [],
                "citations": [{"index": 1, "table_name": "customers"}],
                "query_results": {"columns": ["customer_id"], "rows": [{"customer_id": 1}], "row_count": 1},
                "timings": {"total_ms": 12.3},
            }
            with patch(
                "persistence.conversation_store.uuid.uuid4",
                side_effect=[higher_user_uuid, lower_asst_uuid],
            ):
                store.save_turn_messages(
                    session_id=sid,
                    thread_id=thread.thread_id,
                    user_content="List 5 customers",
                    assistant_content="Here are 5 customers.",
                    assistant_metadata=expected_meta,
                    client_request_id="order-regression-1",
                )

            msgs = store.get_thread_messages(sid, thread.thread_id)
            self.assertEqual(len(msgs), 2)
            self.assertEqual(msgs[0].role, "user")
            self.assertEqual(msgs[1].role, "assistant")
            self.assertIn("generated_sql", msgs[1].metadata_json)
            self.assertEqual(msgs[1].metadata_json["citations"][0]["table_name"], "customers")
            store.delete_thread(sid, thread.thread_id)
        finally:
            pool.close()


@unittest.skipUnless(_live_pg_ready(), "Live PostgreSQL admin database is not configured.")
class LivePostgresCheckpointAndPersistenceTests(unittest.TestCase):
    def test_checkpoint_persists_across_checkpointer_restart(self) -> None:
        mgr1 = PostgresCheckpointManager()
        try:
            saver1 = mgr1.setup()
            tid = str(uuid.uuid4())
            wf1 = EcommerceRAGWorkflow(
                get_retriever=lambda: _StubRetriever(),
                get_sql_generator=lambda: _ScriptedRetryingSQLGen(),
                get_sql_validator=lambda: SQLValidator(
                    schema_path=DEFAULT_SCHEMA_JSON_PATH, validate_via_db=False
                ),
                get_sql_executor=lambda: _FakeExecutor(),
                get_answer_generator=lambda: _StubAnswerGen(),
                checkpointer=saver1,
            )
            wf1.run(
                build_initial_turn_state(
                    question="Show customers",
                    thread_id=tid,
                    session_id=str(uuid.uuid4()),
                ),
                thread_id=tid,
            )
        finally:
            mgr1.close()

        # Re-open fresh pool/checkpointer simulating app restart
        mgr2 = PostgresCheckpointManager()
        try:
            saver2 = mgr2.setup()
            restored = saver2.get_tuple({"configurable": {"thread_id": tid}})
            self.assertIsNotNone(restored)
            mgr2.delete_thread(tid)
        finally:
            mgr2.close()


if __name__ == "__main__":
    unittest.main()

