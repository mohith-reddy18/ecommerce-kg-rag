"""Unit, SQL safety, and PostgreSQL integration tests for NL2SQL & SQL Guard."""

from __future__ import annotations

import datetime
import decimal
import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import psycopg

from db.pg_connection import PostgresConfigError, PostgresConnectionError, PostgresPoolManager, load_postgres_config
from db.schema_extractor import DEFAULT_SCHEMA_JSON_PATH
from nl2sql.sql_generator import GroqSQLGenerator
from retrieval.hybrid_retriever import (
    RetrievalResult,
    RetrievedColumn,
    RetrievedRelationship,
    RetrievedTable,
)
from semantic_gen.groq_client import GroqSemanticClient
from sql_guard.executor import ReadOnlyPostgresExecutor
from sql_guard.validator import SQLValidationError, SQLValidator


def _pg_available() -> bool:
    try:
        load_postgres_config(readonly=True)
        pool = PostgresPoolManager(readonly=True)
        try:
            return pool.verify_connectivity() >= 15
        finally:
            pool.close()
    except (PostgresConfigError, PostgresConnectionError, Exception):
        return False


def _build_sample_retrieval() -> RetrievalResult:
    tables = [
        RetrievedTable(
            table_name="customers",
            description="Registered customer accounts.",
            primary_keys=["customer_id"],
            score=0.9,
            selection_reason="Semantic match",
            is_seed=True,
            columns=[
                RetrievedColumn("customer_id", "INTEGER", "PK", True, False),
                RetrievedColumn("first_name", "TEXT", "First name", False, False),
                RetrievedColumn("last_name", "TEXT", "Last name", False, False),
                RetrievedColumn("account_status", "TEXT", "Status", False, False),
            ],
        ),
        RetrievedTable(
            table_name="orders",
            description="Customer purchase orders.",
            primary_keys=["order_id"],
            score=0.85,
            selection_reason="Join bridge",
            is_join_bridge=True,
            columns=[
                RetrievedColumn("order_id", "INTEGER", "PK", True, False),
                RetrievedColumn("customer_id", "INTEGER", "FK", False, True),
                RetrievedColumn("total_amount", "NUMERIC", "Order total", False, False),
                RetrievedColumn("status", "TEXT", "Order status", False, False),
            ],
        ),
    ]
    rels = [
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
    ]
    return RetrievalResult(
        question="sample",
        tables=tables,
        relationships=rels,
        semantic_hits=[],
        prompt_context="Table customers, Table orders",
    )


class _MockGroqSDKForSQL:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.last_messages = None
        self.chat = SimpleNamespace(completions=self)

    def create(self, model: str, messages: list[dict[str, str]], **kwargs):
        del model, kwargs
        self.last_messages = messages
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(self.payload)))]
        )


class NL2SQLAndPostgresGuardUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.validator = SQLValidator(
            schema_path=DEFAULT_SCHEMA_JSON_PATH,
            max_rows=50,
            validate_via_db=False,
        )

    def test_sql_generator_instructs_postgresql_and_handles_unanswerable(self) -> None:
        retrieval = _build_sample_retrieval()

        ok_sdk = _MockGroqSDKForSQL(
            {
                "answerable": True,
                "sql": (
                    "SELECT c.customer_id, c.first_name, COUNT(o.order_id) AS order_count "
                    "FROM customers c JOIN orders o ON c.customer_id = o.customer_id "
                    "GROUP BY c.customer_id, c.first_name ORDER BY order_count DESC LIMIT 10"
                ),
                "explanation": "Counts orders per customer.",
                "parameters": [],
                "unanswerable_reason": None,
            }
        )
        gen = GroqSQLGenerator(GroqSemanticClient(client=ok_sdk))
        res = gen.generate_sql("How many orders did each customer place?", retrieval)
        self.assertTrue(res.answerable)
        self.assertIn("PostgreSQL", ok_sdk.last_messages[0]["content"])
        self.assertIn("JOIN orders", res.sql or "")

        no_sdk = _MockGroqSDKForSQL(
            {
                "answerable": False,
                "sql": None,
                "explanation": "The e-commerce schema does not store weather data.",
                "parameters": [],
                "unanswerable_reason": "No weather table or columns exist in the database.",
            }
        )
        gen_no = GroqSQLGenerator(GroqSemanticClient(client=no_sdk))
        res_no = gen_no.generate_sql("What is the weather in Tokyo?", retrieval)
        self.assertFalse(res_no.answerable)
        self.assertIsNone(res_no.sql)
        self.assertIn("weather", (res_no.unanswerable_reason or "").lower())

    def test_validator_rejects_unsafe_modifying_multi_system_and_private_queries(self) -> None:
        unsafe_queries = [
            "INSERT INTO customers (first_name, last_name, email) VALUES ('a', 'b', 'c@x.com')",
            "UPDATE customers SET first_name = 'hacked'",
            "DELETE FROM orders",
            "DROP TABLE customers",
            "ALTER TABLE products ADD COLUMN extra TEXT",
            "CREATE TABLE evil (id INT)",
            "TRUNCATE TABLE customers",
            "COPY customers TO STDOUT",
            "GRANT SELECT ON customers TO PUBLIC",
            "REVOKE ALL ON customers FROM PUBLIC",
            "DO $$ BEGIN PERFORM 1; END $$;",
            "SET statement_timeout = 0",
            "SHOW server_version",
            "EXPLAIN SELECT * FROM customers",
            "CALL some_proc()",
            "VACUUM customers",
            "ANALYZE customers",
            "SELECT * FROM customers; DROP TABLE orders;",
            "SELECT * FROM pg_catalog.pg_tables",
            "SELECT * FROM pg_stat_activity",
            "SELECT * FROM information_schema.tables",
            "SELECT pg_sleep(5) FROM customers",
            "SELECT pg_read_file('/etc/passwd') FROM customers",
            "SELECT * INTO temp_evil FROM customers",
            "SELECT customer_id FROM customers FOR UPDATE",
            "SELECT customer_id FROM customers FOR SHARE",
            "SELECT $$DROP TABLE customers$$ FROM customers",
            "SELECT version() FROM customers",
            "SELECT current_database() FROM customers",
            "SELECT * FROM app_sessions",
            "SELECT * FROM chat_threads",
            "SELECT * FROM chat_messages",
            "SELECT * FROM checkpoints",
            "SELECT * FROM app.chat_threads",
            "SELECT * FROM sqlite_master",
            "SELECT * FROM employees",
            "SELECT c.salary FROM customers c",
            "SELECT c.first_name FROM customers c JOIN products p ON c.first_name = p.name",
            "SELECT c.customer_id FROM customers c JOIN products p ON c.customer_id = p.product_id",
            "WITH x AS (SELECT * FROM customers) DELETE FROM customers",
        ]
        for bad_sql in unsafe_queries:
            with self.subTest(bad_sql=bad_sql):
                with self.assertRaises(SQLValidationError):
                    self.validator.validate(bad_sql)

    def test_validator_allows_shared_fk_join_casts_and_normalizes_placeholders(self) -> None:
        q_shared = self.validator.validate(
            "SELECT oi.order_id, p.payment_method "
            "FROM order_items oi JOIN payments p ON oi.order_id = p.order_id"
        )
        self.assertIn("order_items", q_shared.referenced_tables)
        self.assertIn("payments", q_shared.referenced_tables)

        q_named = self.validator.validate(
            "SELECT customer_id, first_name::text FROM customers "
            "WHERE first_name = :fname AND email != 'x:y?' LIMIT 5",
            parameters={"fname": "Priya"},
        )
        self.assertIn("%(fname)s", q_named.validated_sql)
        self.assertIn("first_name::text", q_named.validated_sql)
        self.assertIn("'x:y?'", q_named.validated_sql)

        q_pos = self.validator.validate(
            "SELECT customer_id FROM customers WHERE first_name = ? LIMIT 5",
            parameters=["Priya"],
        )
        self.assertIn("%s", q_pos.validated_sql)

    def test_validator_allows_aliased_ctes_and_rejects_unknown_aliases(self) -> None:
        cte_sql = (
            "WITH order_summary AS ("
            "  SELECT customer_id, COUNT(*) AS num_orders, SUM(total_amount) AS total_spent "
            "  FROM orders GROUP BY customer_id"
            "), review_summary AS ("
            "  SELECT customer_id, COUNT(*) AS num_reviews, AVG(rating) AS avg_rating "
            "  FROM reviews GROUP BY customer_id"
            ") "
            "SELECT c.first_name, c.last_name, o.num_orders, o.total_spent, "
            "r.num_reviews, r.avg_rating "
            "FROM customers c "
            "JOIN order_summary o ON c.customer_id = o.customer_id "
            "LEFT JOIN review_summary r ON c.customer_id = r.customer_id "
            "ORDER BY o.total_spent DESC LIMIT 3"
        )
        validated = self.validator.validate(cte_sql)
        self.assertEqual(validated.referenced_tables, ["customers", "orders", "reviews"])

        # Same alias reused on both physical table inside CTE and CTE itself in outer query
        reused_alias_sql = (
            "WITH order_summary AS ("
            "  SELECT o.customer_id, COUNT(*) AS num_orders FROM orders o GROUP BY o.customer_id"
            ") "
            "SELECT c.first_name, o.num_orders "
            "FROM customers c JOIN order_summary o ON c.customer_id = o.customer_id LIMIT 3"
        )
        self.assertIn("orders", self.validator.validate(reused_alias_sql).referenced_tables)

        # Genuine unknown aliases must still be rejected
        with self.assertRaises(SQLValidationError):
            self.validator.validate("SELECT z.customer_id FROM customers c")

    def test_validator_enforces_max_rows_limit(self) -> None:
        v_no_limit = self.validator.validate("SELECT customer_id, first_name FROM customers")
        self.assertTrue(v_no_limit.limit_enforced_by_wrapper)
        self.assertIn("LIMIT 50", v_no_limit.validated_sql)

        v_excess = self.validator.validate("SELECT customer_id FROM customers LIMIT 500")
        self.assertTrue(v_excess.limit_enforced_by_wrapper)
        self.assertIn("LIMIT 50", v_excess.validated_sql)

        v_small = self.validator.validate("SELECT customer_id FROM customers LIMIT 3")
        self.assertFalse(v_small.limit_enforced_by_wrapper)
        self.assertEqual(v_small.validated_sql, "SELECT customer_id FROM customers LIMIT 3")

    def test_executor_serializes_postgres_types_and_handles_timeout_with_mock_pool(self) -> None:
        mock_cursor = MagicMock()
        mock_cursor.description = [
            SimpleNamespace(name="order_id"),
            SimpleNamespace(name="total_amount"),
            SimpleNamespace(name="order_date"),
        ]
        mock_cursor.fetchall.return_value = [
            {
                "order_id": 1,
                "total_amount": decimal.Decimal("129.99"),
                "order_date": datetime.datetime(2026, 2, 1, 10, 30, 0),
            }
        ]
        mock_conn = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_pool = MagicMock()
        mock_pool.connection.return_value.__enter__.return_value = mock_conn

        executor = ReadOnlyPostgresExecutor(pg_pool=mock_pool, timeout_seconds=5.0)
        q = self.validator.validate("SELECT order_id, total_amount, order_date FROM orders LIMIT 5")
        res = executor.execute(q)
        self.assertTrue(res.success)
        self.assertEqual(res.rows[0]["total_amount"], 129.99)
        self.assertEqual(res.rows[0]["order_date"], "2026-02-01T10:30:00")
        executed_sqls = [call.args[0] for call in mock_cursor.execute.call_args_list]
        self.assertEqual(executed_sqls[0], "BEGIN READ ONLY;")
        self.assertIn("SET LOCAL statement_timeout = 5000", executed_sqls[1])
        mock_conn.rollback.assert_called_once()

        # Timeout simulation
        timeout_cursor = MagicMock()
        timeout_cursor.execute.side_effect = [
            None,
            None,
            None,
            psycopg.errors.QueryCanceled("canceling statement due to statement timeout"),
        ]
        mock_conn.cursor.return_value.__enter__.return_value = timeout_cursor
        res_timeout = executor.execute(q)
        self.assertFalse(res_timeout.success)
        self.assertIn("timeout", (res_timeout.error or "").lower())


@unittest.skipUnless(_pg_available(), "Live PostgreSQL read-only database is not configured/reachable.")
class LivePostgresGuardIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ro_pool = PostgresPoolManager(readonly=True)
        cls.validator = SQLValidator(
            schema_path=DEFAULT_SCHEMA_JSON_PATH,
            pg_pool=cls.ro_pool,
            max_rows=50,
            validate_via_db=True,
        )
        cls.executor = ReadOnlyPostgresExecutor(pg_pool=cls.ro_pool, timeout_seconds=5.0)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.ro_pool.close()

    def test_real_postgres_queries_single_two_multi_agg_sort_and_fk_traversal(self) -> None:
        # 1. Single-table filtering and sorting
        q_single = self.validator.validate(
            "SELECT first_name, last_name, email FROM customers "
            "WHERE account_status = 'active' ORDER BY last_name ASC LIMIT 10"
        )
        r_single = self.executor.execute(q_single)
        self.assertTrue(r_single.success, r_single.error)
        self.assertEqual(r_single.row_count, 5)
        self.assertEqual(r_single.columns, ["first_name", "last_name", "email"])

        # 2. Two-table parameterized JOIN
        q_two = self.validator.validate(
            "SELECT c.first_name, o.order_id, o.total_amount "
            "FROM customers c JOIN orders o ON c.customer_id = o.customer_id "
            "WHERE c.first_name = %s ORDER BY o.order_id ASC",
            parameters=["Priya"],
        )
        r_two = self.executor.execute(q_two)
        self.assertTrue(r_two.success, r_two.error)
        self.assertEqual(r_two.row_count, 2)

        # 3. Multiple-table JOIN + Aggregation + GROUP BY + HAVING + ORDER BY
        q_multi = self.validator.validate(
            "SELECT cat.name AS category_name, ROUND(SUM(oi.line_total), 2) AS revenue, "
            "SUM(oi.quantity) AS units_sold "
            "FROM order_items oi "
            "JOIN products p ON oi.product_id = p.product_id "
            "JOIN categories cat ON p.category_id = cat.category_id "
            "GROUP BY cat.category_id, cat.name "
            "HAVING SUM(oi.line_total) > 0 "
            "ORDER BY revenue DESC"
        )
        r_multi = self.executor.execute(q_multi)
        self.assertTrue(r_multi.success, r_multi.error)
        self.assertGreaterEqual(r_multi.row_count, 4)
        self.assertEqual(r_multi.rows[0]["category_name"], "Computers & Accessories")

        # 4. Self-referencing categories traversal
        q_self = self.validator.validate(
            "SELECT child.name AS child_category, parent.name AS parent_category "
            "FROM categories child "
            "JOIN categories parent ON child.parent_category_id = parent.category_id "
            "ORDER BY child.name"
        )
        r_self = self.executor.execute(q_self)
        self.assertTrue(r_self.success, r_self.error)
        self.assertEqual(r_self.row_count, 2)

        # 5. Empty results handled gracefully
        q_empty = self.validator.validate(
            "SELECT customer_id FROM customers WHERE email = 'nobody@example.com'"
        )
        r_empty = self.executor.execute(q_empty)
        self.assertTrue(r_empty.success, r_empty.error)
        self.assertEqual(r_empty.row_count, 0)
        self.assertEqual(r_empty.rows, [])

    def test_real_postgres_timeout_protection(self) -> None:
        slow_executor = ReadOnlyPostgresExecutor(pg_pool=self.ro_pool, timeout_seconds=0.001)
        q_heavy = self.validator.validate(
            "WITH RECURSIVE cnt(x) AS ("
            "  SELECT 1 UNION ALL SELECT x + 1 FROM cnt WHERE x < 5000000"
            ") SELECT COUNT(*) AS total FROM cnt, customers"
        )
        res = slow_executor.execute(q_heavy)
        self.assertFalse(res.success)
        self.assertIn("timeout", (res.error or "").lower())


if __name__ == "__main__":
    unittest.main()
