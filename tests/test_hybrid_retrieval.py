"""Unit and live-integration tests for Part 6: Hybrid Graph RAG Retrieval."""

import math
import unittest
from typing import Any

from knowledge_graph.neo4j_connection import has_valid_neo4j_config
from retrieval.hybrid_retriever import (
    FETCH_NEIGHBOR_TABLES_CYPHER,
    FETCH_RELATIONSHIPS_FOR_TABLES_CYPHER,
    FETCH_SECOND_HOP_PARENTS_CYPHER,
    FETCH_SHORTEST_JOIN_PATHS_CYPHER,
    FETCH_TABLES_AND_COLUMNS_CYPHER,
    HybridRetriever,
    RetrievalError,
)


class _StubEmbedder:
    model_name = "stub-embedder"
    embedding_dimension = 4

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vec = [1.0, 2.0, 3.0, 4.0]
        norm = math.sqrt(sum(x * x for x in vec))
        return [[x / norm for x in vec] for _ in texts]


class _StubVectorStore:
    def query_similar_tables(
        self,
        query_embedding: list[float],
        top_k: int = 6,
    ) -> list[dict[str, Any]]:
        del query_embedding
        return [
            {
                "doc_id": "table:customers",
                "document_type": "table",
                "table_name": "customers",
                "column_name": None,
                "similarity": 0.85,
                "description": "Stores registered customer accounts.",
            },
            {
                "doc_id": "table:products",
                "document_type": "table",
                "table_name": "products",
                "column_name": None,
                "similarity": 0.80,
                "description": "Stores catalog products.",
            },
        ][:top_k]

    def query_similar_columns(
        self,
        query_embedding: list[float],
        top_k: int = 8,
    ) -> list[dict[str, Any]]:
        del query_embedding
        return [
            {
                "doc_id": "column:customers.first_name",
                "document_type": "column",
                "table_name": "customers",
                "column_name": "first_name",
                "similarity": 0.78,
                "description": "Customer first name.",
            },
            {
                "doc_id": "column:products.name",
                "document_type": "column",
                "table_name": "products",
                "column_name": "name",
                "similarity": 0.72,
                "description": "Product display name.",
            },
            {
                "doc_id": "column:customers.email",
                "document_type": "column",
                "table_name": "customers",
                "column_name": "email",
                "similarity": 0.65,
                "description": "Customer email address.",
            },
        ][:top_k]


class _FakeNeo4jTx:
    def run(self, query: str, **params) -> list[dict[str, Any]]:
        q = query.strip()
        if q == FETCH_SHORTEST_JOIN_PATHS_CYPHER.strip():
            return [
                {
                    "src_table": "customers",
                    "dst_table": "products",
                    "path_tables": ["customers", "orders", "order_items", "products"],
                    "ref_ids": [
                        "REFERENCES:orders.customer_id->customers.customer_id",
                        "REFERENCES:order_items.order_id->orders.order_id",
                        "REFERENCES:order_items.product_id->products.product_id",
                    ],
                }
            ]
        if q == FETCH_NEIGHBOR_TABLES_CYPHER.strip():
            return [
                {
                    "neighbor_table": "categories",
                    "via_ref_ids": ["REFERENCES:products.category_id->categories.category_id"],
                    "connection_count": 1,
                }
            ]
        if q == FETCH_SECOND_HOP_PARENTS_CYPHER.strip():
            return []
        if q == FETCH_TABLES_AND_COLUMNS_CYPHER.strip():
            sample_tables = {
                "customers": {
                    "table_name": "customers",
                    "table_description": "Registered shoppers",
                    "primary_keys": "customer_id",
                    "columns": [
                        {
                            "column_name": "customer_id",
                            "data_type": "INTEGER",
                            "description": "PK",
                            "is_primary_key": True,
                            "is_foreign_key": False,
                            "not_null": False,
                            "default_value": "",
                        },
                        {
                            "column_name": "first_name",
                            "data_type": "TEXT",
                            "description": "First name",
                            "is_primary_key": False,
                            "is_foreign_key": False,
                            "not_null": True,
                            "default_value": "",
                        },
                    ],
                },
                "orders": {
                    "table_name": "orders",
                    "table_description": "Customer orders",
                    "primary_keys": "order_id",
                    "columns": [
                        {
                            "column_name": "order_id",
                            "data_type": "INTEGER",
                            "description": "PK",
                            "is_primary_key": True,
                            "is_foreign_key": False,
                            "not_null": False,
                            "default_value": "",
                        },
                        {
                            "column_name": "customer_id",
                            "data_type": "INTEGER",
                            "description": "FK to customers",
                            "is_primary_key": False,
                            "is_foreign_key": True,
                            "not_null": True,
                            "default_value": "",
                        },
                    ],
                },
                "order_items": {
                    "table_name": "order_items",
                    "table_description": "Line items",
                    "primary_keys": "order_item_id",
                    "columns": [
                        {
                            "column_name": "order_id",
                            "data_type": "INTEGER",
                            "description": "FK to orders",
                            "is_primary_key": False,
                            "is_foreign_key": True,
                            "not_null": True,
                            "default_value": "",
                        },
                        {
                            "column_name": "product_id",
                            "data_type": "INTEGER",
                            "description": "FK to products",
                            "is_primary_key": False,
                            "is_foreign_key": True,
                            "not_null": True,
                            "default_value": "",
                        },
                    ],
                },
                "products": {
                    "table_name": "products",
                    "table_description": "Catalog products",
                    "primary_keys": "product_id",
                    "columns": [
                        {
                            "column_name": "product_id",
                            "data_type": "INTEGER",
                            "description": "PK",
                            "is_primary_key": True,
                            "is_foreign_key": False,
                            "not_null": False,
                            "default_value": "",
                        },
                        {
                            "column_name": "name",
                            "data_type": "TEXT",
                            "description": "Product name",
                            "is_primary_key": False,
                            "is_foreign_key": False,
                            "not_null": True,
                            "default_value": "",
                        },
                    ],
                },
                "categories": {
                    "table_name": "categories",
                    "table_description": "Product categories",
                    "primary_keys": "category_id",
                    "columns": [
                        {
                            "column_name": "category_id",
                            "data_type": "INTEGER",
                            "description": "PK",
                            "is_primary_key": True,
                            "is_foreign_key": False,
                            "not_null": False,
                            "default_value": "",
                        }
                    ],
                },
            }
            return [sample_tables[t] for t in params["table_names"] if t in sample_tables]
        if q == FETCH_RELATIONSHIPS_FOR_TABLES_CYPHER.strip():
            selected = set(params["table_names"])
            rels = [
                {
                    "id": "REFERENCES:orders.customer_id->customers.customer_id",
                    "source_table": "orders",
                    "source_column": "customer_id",
                    "referenced_table": "customers",
                    "referenced_column": "customer_id",
                    "on_update": "NO ACTION",
                    "on_delete": "RESTRICT",
                    "description": "orders.customer_id references customers.customer_id.",
                },
                {
                    "id": "REFERENCES:order_items.order_id->orders.order_id",
                    "source_table": "order_items",
                    "source_column": "order_id",
                    "referenced_table": "orders",
                    "referenced_column": "order_id",
                    "on_update": "NO ACTION",
                    "on_delete": "CASCADE",
                    "description": "order_items.order_id references orders.order_id.",
                },
                {
                    "id": "REFERENCES:order_items.product_id->products.product_id",
                    "source_table": "order_items",
                    "source_column": "product_id",
                    "referenced_table": "products",
                    "referenced_column": "product_id",
                    "on_update": "NO ACTION",
                    "on_delete": "RESTRICT",
                    "description": "order_items.product_id references products.product_id.",
                },
            ]
            return [
                r for r in rels if r["source_table"] in selected and r["referenced_table"] in selected
            ]
        raise AssertionError(f"Unexpected Cypher query: {q}")


class _StubNeo4jConn:
    def execute_read(self, work_fn):
        return work_fn(_FakeNeo4jTx())


class HybridRetrievalTests(unittest.TestCase):
    def test_hybrid_retrieval_combines_vector_and_neo4j_bridge_paths(self) -> None:
        retriever = HybridRetriever(
            embedder=_StubEmbedder(),
            vector_store=_StubVectorStore(),
            neo4j_conn=_StubNeo4jConn(),
        )
        result = retriever.retrieve("What products did Priya Sharma buy?", top_k=5, max_tables=4)
        table_names = [t.table_name for t in result.tables]

        # Seed tables + essential bridge tables preserved without duplicates.
        self.assertEqual(len(table_names), len(set(table_names)))
        self.assertIn("customers", table_names)
        self.assertIn("products", table_names)
        self.assertIn("orders", table_names)
        self.assertIn("order_items", table_names)

        # Bridge tables carry join-path explanation.
        by_name = {t.table_name: t for t in result.tables}
        self.assertTrue(by_name["orders"].is_join_bridge)
        self.assertIn("bridge table", by_name["orders"].selection_reason.lower())

        # Actual REFERENCES edges preserved in structured output & prompt context.
        self.assertEqual(len(result.relationships), 3)
        self.assertIn("orders.customer_id = customers.customer_id", result.prompt_context)

    def test_empty_question_raises_retrieval_error(self) -> None:
        retriever = HybridRetriever(
            embedder=_StubEmbedder(),
            vector_store=_StubVectorStore(),
            neo4j_conn=_StubNeo4jConn(),
        )
        with self.assertRaises(RetrievalError):
            retriever.retrieve("   ")

    @unittest.skipUnless(
        has_valid_neo4j_config(),
        "Live AuraDB credentials not configured; skipping live hybrid retrieval test.",
    )
    def test_live_neo4j_vector_and_graph_hybrid_retrieval(self) -> None:
        retriever = HybridRetriever()
        result = retriever.retrieve("Which products did Priya Sharma buy and what category are they in?")
        table_names = {t.table_name for t in result.tables}
        self.assertTrue(len(result.tables) >= 2)
        self.assertTrue(len(result.relationships) >= 1)
        self.assertTrue(
            "customers" in table_names or "orders" in table_names or "products" in table_names
        )

    def test_adaptive_seed_ratio_prunes_weak_tail_tables(self) -> None:
        class _TailVectorStore:
            def query_similar_tables(self, query_embedding, top_k=6):
                del query_embedding, top_k
                return [
                    {"doc_id": "table:customers", "document_type": "table", "table_name": "customers", "similarity": 0.60, "description": "Customers"},
                    {"doc_id": "table:orders", "document_type": "table", "table_name": "orders", "similarity": 0.25, "description": "Weak hit"},
                ]

            def query_similar_columns(self, query_embedding, top_k=8):
                del query_embedding, top_k
                return []

        class _SingleTableTx:
            def run(self, query: str, **params):
                q = query.strip()
                if q == FETCH_NEIGHBOR_TABLES_CYPHER.strip():
                    return [{"neighbor_table": "carts", "via_ref_ids": ["r"], "connection_count": 1, "priority_score": 1}]
                if q == FETCH_TABLES_AND_COLUMNS_CYPHER.strip():
                    return [
                        {
                            "table_name": t,
                            "table_description": t,
                            "primary_keys": "id",
                            "columns": [{"column_name": "id", "data_type": "INTEGER", "description": "PK", "is_primary_key": True, "is_foreign_key": False}],
                        }
                        for t in params["table_names"]
                    ]
                if q == FETCH_RELATIONSHIPS_FOR_TABLES_CYPHER.strip():
                    return []
                return []

        class _SingleConn:
            def execute_read(self, fn):
                return fn(_SingleTableTx())

        retriever = HybridRetriever(embedder=_StubEmbedder(), vector_store=_TailVectorStore(), neo4j_conn=_SingleConn())
        result = retriever.retrieve("List customers")
        self.assertEqual([t.table_name for t in result.tables], ["customers"])


if __name__ == "__main__":
    unittest.main()

