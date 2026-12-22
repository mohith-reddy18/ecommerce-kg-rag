"""Unit and integration tests for in-node Schema Embeddings on Neo4j Table & Column nodes."""

import math
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from embeddings.document_builder import (
    DocumentBuildError,
    SchemaDocument,
    build_schema_documents,
)
from embeddings.embedder import (
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingModelError,
    EmbeddingValidationError,
    SchemaEmbedder,
    validate_embeddings,
)
from embeddings.neo4j_vector_store import (
    DEFAULT_COLUMN_VECTOR_INDEX,
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_TABLE_VECTOR_INDEX,
    Neo4jVectorStore,
    Neo4jVectorStoreError,
)
from knowledge_graph.graph_builder import DEFAULT_SEMANTIC_DIR
from knowledge_graph.graph_exporter import DEFAULT_GRAPHML_PATH, load_graph_from_graphml
from knowledge_graph.neo4j_connection import Neo4jConnectionManager, has_valid_neo4j_config


class _DeterministicMockModel:
    """Fast deterministic encoder producing normalized 8-D vectors without downloading."""

    def __init__(self, dimension: int = 8) -> None:
        self._dim = dimension

    def get_sentence_embedding_dimension(self) -> int:
        return self._dim

    def encode(self, texts: list[str], **kwargs) -> list[list[float]]:
        del kwargs
        vectors: list[list[float]] = []
        for idx, text in enumerate(texts):
            raw = [((sum(ord(ch) for ch in text) + idx + d * 17) % 97) + 1.0 for d in range(self._dim)]
            norm = math.sqrt(sum(v * v for v in raw))
            vectors.append([v / norm for v in raw])
        return vectors


class _FakeNeo4jResult:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def single(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def __iter__(self):
        return iter(self._rows)


class _FakeVectorNeo4jTx:
    def __init__(self, state: dict[str, dict[str, Any]]) -> None:
        self.state = state

    def run(self, query: str, **params) -> _FakeNeo4jResult:
        q = query.strip()
        if "MATCH (t:Table {id: row.id})" in q:
            rows = params["rows"]
            for row in rows:
                self.state["tables"][row["id"]] = dict(row)
            return _FakeNeo4jResult([{"processed": len(rows)}])
        if "MATCH (c:Column {id: row.id})" in q:
            rows = params["rows"]
            for row in rows:
                self.state["columns"][row["id"]] = dict(row)
            return _FakeNeo4jResult([{"processed": len(rows)}])
        if "AS embedded_tables" in q:
            return _FakeNeo4jResult(
                [
                    {
                        "embedded_tables": len(self.state["tables"]),
                        "embedded_columns": len(self.state["columns"]),
                        "total_tables": len(self.state["tables"]),
                        "total_columns": len(self.state["columns"]),
                    }
                ]
            )
        if "SHOW VECTOR INDEXES" in q:
            return _FakeNeo4jResult(
                [
                    {"name": name, "state": "ONLINE", "populationPercent": 100.0}
                    for name in params["names"]
                ]
            )
        if "db.index.vector.queryNodes" in q:
            idx_name = params.get("index_name", "")
            is_table = idx_name == DEFAULT_TABLE_VECTOR_INDEX
            bucket = self.state["tables"] if is_table else self.state["columns"]
            matches = [
                {
                    "doc_id": d["id"],
                    "document_type": "table" if is_table else "column",
                    "table_name": d["id"].split(":", 1)[1].split(".", 1)[0],
                    "column_name": None if is_table else d["id"].split(".", 1)[1],
                    "description": d["text"],
                    "text": d["text"],
                    "graph_node_id": d["id"],
                    "raw_score": 0.775,  # (1 + 0.55) / 2 -> expected cosine similarity 0.55
                }
                for d in bucket.values()
            ]
            return _FakeNeo4jResult(matches[: int(params.get("top_k", 6))])
        raise AssertionError(f"Unexpected Cypher in mock vector tx: {q}")


class _FakeVectorNeo4jConn:
    def __init__(self) -> None:
        self.state: dict[str, dict[str, Any]] = {"tables": {}, "columns": {}}
        self.schema_calls: list[str] = []

    def execute_read(self, work_fn):
        return work_fn(_FakeVectorNeo4jTx(self.state))

    def execute_write(self, work_fn):
        return work_fn(_FakeVectorNeo4jTx(self.state))

    def run_schema_statement(self, query: str) -> None:
        self.schema_calls.append(query)


class EmbeddingsUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.documents = build_schema_documents(
            semantic_dir=DEFAULT_SEMANTIC_DIR,
            graph_path=DEFAULT_GRAPHML_PATH,
            require_graph=True,
        )

    def test_yaml_to_document_counts_and_ids_match_knowledge_graph(self) -> None:
        table_docs = [d for d in self.documents if d.metadata["document_type"] == "table"]
        column_docs = [d for d in self.documents if d.metadata["document_type"] == "column"]

        self.assertEqual(len(table_docs), 15)
        self.assertEqual(len(column_docs), 105)
        self.assertEqual(len(self.documents), 120)

        doc_ids = [d.doc_id for d in self.documents]
        self.assertEqual(len(set(doc_ids)), 120)

        graph = load_graph_from_graphml(DEFAULT_GRAPHML_PATH)
        for doc in self.documents:
            self.assertIn(doc.doc_id, graph)
            self.assertEqual(doc.metadata["graph_node_id"], doc.doc_id)

    def test_metadata_correctness_and_primitive_types(self) -> None:
        by_id = {d.doc_id: d for d in self.documents}

        customers_tbl = by_id["table:customers"]
        self.assertEqual(customers_tbl.metadata["document_type"], "table")
        self.assertEqual(customers_tbl.metadata["table_name"], "customers")
        self.assertEqual(customers_tbl.metadata["source_file"], "semantic/customers.yaml")

        orders_fk_col = by_id["column:orders.customer_id"]
        self.assertEqual(orders_fk_col.metadata["document_type"], "column")
        self.assertEqual(orders_fk_col.metadata["table_name"], "orders")
        self.assertEqual(orders_fk_col.metadata["column_name"], "customer_id")
        self.assertTrue(orders_fk_col.metadata["is_foreign_key"])

        for doc in self.documents:
            for val in doc.metadata.values():
                self.assertIsInstance(val, (str, int, float, bool))

    def test_duplicate_id_and_embedding_validation_checks(self) -> None:
        with self.assertRaises(EmbeddingValidationError):
            validate_embeddings([[0.1, float("nan")]], expected_count=1, expected_dimension=2)
        with self.assertRaises(EmbeddingValidationError):
            validate_embeddings([[0.1, float("inf")]], expected_count=1, expected_dimension=2)
        with self.assertRaises(EmbeddingValidationError):
            validate_embeddings([[0.1, 0.2, 0.3]], expected_count=1, expected_dimension=2)

        fake_conn = _FakeVectorNeo4jConn()
        store = Neo4jVectorStore(
            neo4j_conn=fake_conn,
            embedding_model="mock-model",
            embedding_dimension=2,
        )
        dup_doc = SchemaDocument(
            doc_id="table:customers",
            text="desc",
            metadata={"document_type": "table", "table_name": "customers"},
        )
        with self.assertRaises(Neo4jVectorStoreError):
            store.upsert_embeddings([dup_doc, dup_doc], [[0.1, 0.2], [0.3, 0.4]], ensure_indexes=False)

    def test_in_node_vector_upsert_idempotency_and_cosine_scoring(self) -> None:
        embedder = SchemaEmbedder(
            model_name="mock/all-MiniLM-L6-v2",
            model_instance=_DeterministicMockModel(dimension=8),
        )
        vectors = embedder.embed_texts([doc.text for doc in self.documents])
        self.assertEqual(len(vectors), 120)

        fake_conn = _FakeVectorNeo4jConn()
        store = Neo4jVectorStore(
            neo4j_conn=fake_conn,
            embedding_model=embedder.model_name,
            embedding_dimension=8,
        )
        written = store.upsert_embeddings(self.documents, vectors, ensure_indexes=True)
        self.assertEqual(written, 120)

        counts = store.count_embedded_nodes()
        self.assertEqual(counts["embedded_tables"], 15)
        self.assertEqual(counts["embedded_columns"], 105)

        # Idempotent second upsert keeps 15 Tables + 105 Columns.
        store.upsert_embeddings(self.documents, vectors, ensure_indexes=False)
        counts_after = store.count_embedded_nodes()
        self.assertEqual(counts_after["embedded_tables"], 15)
        self.assertEqual(counts_after["embedded_columns"], 105)

        t_hits = store.query_similar_tables([0.2] * 8, top_k=3)
        c_hits = store.query_similar_columns([0.2] * 8, top_k=4)
        self.assertEqual(len(t_hits), 3)
        self.assertEqual(len(c_hits), 4)
        self.assertAlmostEqual(t_hits[0]["similarity"], 0.55, places=4)
        self.assertAlmostEqual(c_hits[0]["similarity"], 0.55, places=4)

    def test_missing_or_malformed_yaml_and_model_load_errors(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            tmp_path = Path(tmp_dir)
            with self.assertRaises(FileNotFoundError):
                build_schema_documents(semantic_dir=tmp_path / "missing_semantic", graph_path=None)

            bad_dir = tmp_path / "bad_semantic"
            bad_dir.mkdir()
            (bad_dir / "customers.yaml").write_text("table_name: customers\nbad: [", encoding="utf-8")
            with self.assertRaises(DocumentBuildError):
                build_schema_documents(semantic_dir=bad_dir, graph_path=None)

        with patch(
            "embeddings.embedder.SchemaEmbedder._load_sentence_transformer",
            side_effect=EmbeddingModelError("Download failed"),
        ):
            with self.assertRaises(EmbeddingModelError):
                SchemaEmbedder(model_name="invalid/model-name")

    @unittest.skipUnless(
        has_valid_neo4j_config(),
        "Live AuraDB credentials not configured; skipping live Neo4j in-node vector test.",
    )
    def test_live_sentence_transformer_and_in_node_neo4j_vector_indexes(self) -> None:
        embedder = SchemaEmbedder(model_name=DEFAULT_EMBEDDING_MODEL)
        self.assertEqual(embedder.embedding_dimension, DEFAULT_EMBEDDING_DIMENSION)

        with Neo4jConnectionManager() as conn:
            store = Neo4jVectorStore(
                neo4j_conn=conn,
                table_index_name=DEFAULT_TABLE_VECTOR_INDEX,
                column_index_name=DEFAULT_COLUMN_VECTOR_INDEX,
                embedding_model=embedder.model_name,
                embedding_dimension=DEFAULT_EMBEDDING_DIMENSION,
            )
            summary = store.verify_in_node_integrity()
            counts = summary["counts"]
            self.assertEqual(counts["table_nodes"], 15)
            self.assertEqual(counts["column_nodes"], 105)
            self.assertEqual(counts["embedded_tables"], 15)
            self.assertEqual(counts["embedded_columns"], 105)
            self.assertEqual(counts["schema_doc_nodes"], 0)
            self.assertEqual(counts["describes_rels"], 0)
            self.assertEqual(counts["has_column_rels"], 105)
            self.assertEqual(counts["references_rels"], 20)
            self.assertEqual(summary["vector_indexes"][DEFAULT_TABLE_VECTOR_INDEX]["state"], "ONLINE")
            self.assertEqual(summary["vector_indexes"][DEFAULT_COLUMN_VECTOR_INDEX]["state"], "ONLINE")

            q_vec = embedder.embed_texts(["List active customer emails"])[0]
            t_hits = store.query_similar_tables(q_vec, top_k=3)
            c_hits = store.query_similar_columns(q_vec, top_k=3)
            self.assertEqual(t_hits[0]["table_name"], "customers")
            self.assertEqual(c_hits[0]["table_name"], "customers")


if __name__ == "__main__":
    unittest.main()
