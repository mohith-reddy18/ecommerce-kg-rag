"""Neo4j AuraDB in-node vector storage, indexing, and semantic search on Table and Column nodes."""

import math
import time
from typing import Any

from embeddings.document_builder import SchemaDocument
from embeddings.embedder import DEFAULT_EMBEDDING_MODEL, validate_embeddings
from knowledge_graph.neo4j_connection import Neo4jConnectionError, Neo4jConnectionManager

DEFAULT_TABLE_VECTOR_INDEX = "table_embedding_idx"
DEFAULT_COLUMN_VECTOR_INDEX = "column_embedding_idx"
DEFAULT_EMBEDDING_DIMENSION = 384
DEFAULT_SIMILARITY_FUNCTION = "cosine"

OBSOLETE_SCHEMA_DOC_DROPS: list[str] = [
    "DROP INDEX schema_document_embedding_idx IF EXISTS",
    "DROP INDEX schema_doc_type_idx IF EXISTS",
    "DROP INDEX schema_doc_table_idx IF EXISTS",
    "DROP CONSTRAINT schema_doc_id_unique IF EXISTS",
]

UPSERT_TABLE_EMBEDDINGS_CYPHER = """
UNWIND $rows AS row
MATCH (t:Table {id: row.id})
SET t.text = row.text,
    t.document_type = 'table',
    t.source_file = row.source_file,
    t.column_count = row.column_count,
    t.embedding_model = row.embedding_model,
    t.embedding_dimension = row.embedding_dimension,
    t.embedding = row.embedding
RETURN count(t) AS processed
"""

UPSERT_COLUMN_EMBEDDINGS_CYPHER = """
UNWIND $rows AS row
MATCH (c:Column {id: row.id})
SET c.text = row.text,
    c.document_type = 'column',
    c.source_file = row.source_file,
    c.embedding_model = row.embedding_model,
    c.embedding_dimension = row.embedding_dimension,
    c.embedding = row.embedding
RETURN count(c) AS processed
"""

TABLE_VECTOR_QUERY_CYPHER = """
CALL db.index.vector.queryNodes($index_name, $top_k, $query_embedding)
YIELD node, score
RETURN node.id AS doc_id,
       'table' AS document_type,
       node.table_name AS table_name,
       NULL AS column_name,
       coalesce(node.description, node.text) AS description,
       coalesce(node.text, node.description) AS text,
       node.id AS graph_node_id,
       score AS raw_score
ORDER BY raw_score DESC
"""

COLUMN_VECTOR_QUERY_CYPHER = """
CALL db.index.vector.queryNodes($index_name, $top_k, $query_embedding)
YIELD node, score
RETURN node.id AS doc_id,
       'column' AS document_type,
       node.parent_table AS table_name,
       node.column_name AS column_name,
       coalesce(node.description, node.text) AS description,
       coalesce(node.text, node.description) AS text,
       node.id AS graph_node_id,
       score AS raw_score
ORDER BY raw_score DESC
"""


class Neo4jVectorStoreError(RuntimeError):
    """Raised when Neo4j vector index setup, embedding upsert, or search fails."""


class Neo4jVectorStore:
    """Stores 384-d embeddings directly on Table and Column nodes and searches both vector indexes."""

    def __init__(
        self,
        neo4j_conn: Neo4jConnectionManager | None = None,
        table_index_name: str = DEFAULT_TABLE_VECTOR_INDEX,
        column_index_name: str = DEFAULT_COLUMN_VECTOR_INDEX,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        embedding_dimension: int = DEFAULT_EMBEDDING_DIMENSION,
        similarity_function: str = DEFAULT_SIMILARITY_FUNCTION,
    ) -> None:
        self._neo4j_conn = neo4j_conn
        self.table_index_name = table_index_name
        self.column_index_name = column_index_name
        self.embedding_model = embedding_model
        self.embedding_dimension = int(embedding_dimension)
        self.similarity_function = similarity_function.strip().lower()
        if self.similarity_function not in ("cosine", "euclidean"):
            raise ValueError(
                f"Unsupported Neo4j vector similarity '{similarity_function}'. "
                "Expected 'cosine' or 'euclidean'."
            )

    def _run_read(self, work_fn: Any) -> Any:
        if self._neo4j_conn is not None:
            return self._neo4j_conn.execute_read(work_fn)
        with Neo4jConnectionManager() as conn:
            return conn.execute_read(work_fn)

    def _run_write(self, work_fn: Any) -> Any:
        if self._neo4j_conn is not None:
            return self._neo4j_conn.execute_write(work_fn)
        with Neo4jConnectionManager() as conn:
            return conn.execute_write(work_fn)

    def _run_schema(self, query: str) -> None:
        if self._neo4j_conn is not None:
            self._neo4j_conn.run_schema_statement(query)
            return
        with Neo4jConnectionManager() as conn:
            conn.run_schema_statement(query)

    def ensure_vector_indexes(
        self,
        wait_online: bool = True,
        timeout_seconds: float = 60.0,
    ) -> dict[str, dict[str, Any]]:
        """Idempotently create Table.embedding and Column.embedding vector indexes and await ONLINE."""
        if self.embedding_dimension <= 0:
            raise Neo4jVectorStoreError(
                f"Embedding dimension must be positive, got {self.embedding_dimension}."
            )

        safe_table_idx = self.table_index_name.replace("`", "")
        safe_col_idx = self.column_index_name.replace("`", "")
        dims = int(self.embedding_dimension)
        sim = self.similarity_function

        table_ddl = (
            f"CREATE VECTOR INDEX `{safe_table_idx}` IF NOT EXISTS "
            "FOR (t:Table) ON (t.embedding) "
            "OPTIONS {indexConfig: {"
            f"`vector.dimensions`: {dims}, `vector.similarity_function`: '{sim}'"
            "}}"
        )
        col_ddl = (
            f"CREATE VECTOR INDEX `{safe_col_idx}` IF NOT EXISTS "
            "FOR (c:Column) ON (c.embedding) "
            "OPTIONS {indexConfig: {"
            f"`vector.dimensions`: {dims}, `vector.similarity_function`: '{sim}'"
            "}}"
        )

        try:
            self._run_schema(table_ddl)
            self._run_schema(col_ddl)
        except Neo4jConnectionError as exc:
            raise Neo4jVectorStoreError(
                f"Failed to create Table/Column Neo4j vector indexes: {exc}"
            ) from exc

        if not wait_online:
            return self.get_vector_indexes_status()

        deadline = time.monotonic() + timeout_seconds
        last_status: dict[str, dict[str, Any]] = {}
        while time.monotonic() <= deadline:
            last_status = self.get_vector_indexes_status()
            t_state = last_status[self.table_index_name].get("state")
            c_state = last_status[self.column_index_name].get("state")
            if t_state == "ONLINE" and c_state == "ONLINE":
                return last_status
            if t_state == "FAILED" or c_state == "FAILED":
                raise Neo4jVectorStoreError(f"Neo4j vector index failed: {last_status}")
            time.sleep(0.3)

        raise Neo4jVectorStoreError(
            f"Timed out waiting for Table/Column vector indexes to become ONLINE: {last_status}"
        )

    def get_vector_indexes_status(self) -> dict[str, dict[str, Any]]:
        """Inspect Table and Column vector index statuses from Neo4j."""

        def _fetch(tx: Any) -> dict[str, dict[str, Any]]:
            found: dict[str, dict[str, Any]] = {}
            for rec in tx.run(
                "SHOW VECTOR INDEXES "
                "YIELD name, state, populationPercent, entityType, labelsOrTypes, properties, options "
                "WHERE name IN $names "
                "RETURN name, state, populationPercent, entityType, labelsOrTypes, properties, options",
                names=[self.table_index_name, self.column_index_name],
            ):
                data = dict(rec)
                data["exists"] = True
                found[str(data["name"])] = data

            for idx_name in (self.table_index_name, self.column_index_name):
                if idx_name not in found:
                    found[idx_name] = {"name": idx_name, "exists": False, "state": "MISSING"}
            return found

        try:
            return self._run_read(_fetch)
        except Neo4jConnectionError as exc:
            raise Neo4jVectorStoreError(
                f"Unable to query Neo4j vector index statuses: {exc}"
            ) from exc

    def count_embedded_nodes(self) -> dict[str, int]:
        """Count Table and Column nodes that have an embedding property."""

        def _counts(tx: Any) -> dict[str, int]:
            rec = tx.run(
                """
                RETURN count{(t:Table) WHERE t.embedding IS NOT NULL} AS embedded_tables,
                       count{(c:Column) WHERE c.embedding IS NOT NULL} AS embedded_columns,
                       count{(t:Table)} AS total_tables,
                       count{(c:Column)} AS total_columns
                """
            ).single()
            return {k: int(v) for k, v in dict(rec).items()} if rec else {}

        try:
            return self._run_read(_counts)
        except Neo4jConnectionError as exc:
            raise Neo4jVectorStoreError(f"Failed to count embedded nodes: {exc}") from exc

    def upsert_embeddings(
        self,
        documents: list[SchemaDocument],
        embeddings: list[list[float]],
        ensure_indexes: bool = True,
    ) -> int:
        """Idempotently store embeddings directly on existing Table and Column nodes."""
        if not documents:
            raise Neo4jVectorStoreError("Cannot upsert an empty list of documents.")

        detected_dim = validate_embeddings(
            embeddings,
            expected_count=len(documents),
            expected_dimension=self.embedding_dimension,
        )

        ids = [doc.doc_id for doc in documents]
        if len(set(ids)) != len(ids):
            raise Neo4jVectorStoreError("Duplicate document IDs detected in upsert batch.")

        if ensure_indexes:
            self.ensure_vector_indexes(wait_online=False)

        table_rows: list[dict[str, Any]] = []
        column_rows: list[dict[str, Any]] = []

        for doc, vec in zip(documents, embeddings):
            meta = doc.metadata
            doc_type = str(meta.get("document_type", ""))
            float_vec = [float(v) for v in vec]
            common = {
                "id": str(meta.get("graph_node_id", doc.doc_id)),
                "text": doc.text,
                "source_file": str(meta.get("source_file", "")),
                "embedding_model": self.embedding_model,
                "embedding_dimension": detected_dim,
                "embedding": float_vec,
            }
            if doc_type == "table":
                common["column_count"] = int(meta.get("column_count", 0))
                table_rows.append(common)
            elif doc_type == "column":
                column_rows.append(common)
            else:
                raise Neo4jVectorStoreError(
                    f"Unsupported document_type '{doc_type}' on '{doc.doc_id}'."
                )

        def _write(tx: Any) -> int:
            processed = 0
            if table_rows:
                rec_t = tx.run(UPSERT_TABLE_EMBEDDINGS_CYPHER, rows=table_rows).single()
                processed += int(rec_t["processed"]) if rec_t else 0
            if column_rows:
                rec_c = tx.run(UPSERT_COLUMN_EMBEDDINGS_CYPHER, rows=column_rows).single()
                processed += int(rec_c["processed"]) if rec_c else 0
            return processed

        try:
            total_written = self._run_write(_write)
        except Neo4jConnectionError as exc:
            raise Neo4jVectorStoreError(
                f"Failed to store embeddings on Table/Column nodes: {exc}"
            ) from exc

        if total_written != len(documents):
            raise Neo4jVectorStoreError(
                f"Expected to update {len(documents)} Table/Column nodes, updated {total_written}. "
                "Ensure the Knowledge Graph Table and Column nodes exist first."
            )

        if ensure_indexes:
            self.ensure_vector_indexes(wait_online=True)

        return total_written

    def migrate_from_schema_documents_and_cleanup(self) -> dict[str, Any]:
        """Copy embeddings from legacy SchemaDocument nodes onto Table/Column nodes, then remove legacy nodes."""

        def _copy_if_present(tx: Any) -> dict[str, int]:
            rec_t = tx.run(
                """
                MATCH (d:SchemaDocument {document_type: 'table'})-[:DESCRIBES]->(t:Table)
                WHERE d.embedding IS NOT NULL
                SET t.embedding = d.embedding,
                    t.text = coalesce(d.text, t.description),
                    t.document_type = 'table',
                    t.source_file = d.source_file,
                    t.column_count = d.column_count,
                    t.embedding_model = coalesce(d.embedding_model, $model),
                    t.embedding_dimension = coalesce(d.embedding_dimension, $dim)
                RETURN count(t) AS copied_tables
                """,
                model=self.embedding_model,
                dim=self.embedding_dimension,
            ).single()
            rec_c = tx.run(
                """
                MATCH (d:SchemaDocument {document_type: 'column'})-[:DESCRIBES]->(c:Column)
                WHERE d.embedding IS NOT NULL
                SET c.embedding = d.embedding,
                    c.text = coalesce(d.text, c.description),
                    c.document_type = 'column',
                    c.source_file = d.source_file,
                    c.embedding_model = coalesce(d.embedding_model, $model),
                    c.embedding_dimension = coalesce(d.embedding_dimension, $dim)
                RETURN count(c) AS copied_columns
                """,
                model=self.embedding_model,
                dim=self.embedding_dimension,
            ).single()
            return {
                "copied_tables": int(rec_t["copied_tables"]) if rec_t else 0,
                "copied_columns": int(rec_c["copied_columns"]) if rec_c else 0,
            }

        copied = self._run_write(_copy_if_present)
        self.ensure_vector_indexes(wait_online=True)

        # Verify all 15 Table and 105 Column nodes have valid 384-d vectors BEFORE deleting legacy nodes.
        def _check_embeddings_ready(tx: Any) -> dict[str, Any]:
            t_rows = [
                dict(r)
                for r in tx.run("MATCH (t:Table) RETURN t.id AS id, t.embedding AS embedding")
            ]
            c_rows = [
                dict(r)
                for r in tx.run("MATCH (c:Column) RETURN c.id AS id, c.embedding AS embedding")
            ]
            return {"tables": t_rows, "columns": c_rows}

        node_vecs = self._run_read(_check_embeddings_ready)
        for group_name, rows in node_vecs.items():
            for r in rows:
                vec = r.get("embedding")
                if (
                    not isinstance(vec, list)
                    or len(vec) != self.embedding_dimension
                    or not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in vec)
                ):
                    raise Neo4jVectorStoreError(
                        f"Refusing to remove SchemaDocument nodes: invalid embedding on {group_name} '{r.get('id')}'."
                    )

        # Drop obsolete indexes/constraints and delete legacy SchemaDocument nodes & DESCRIBES edges.
        for drop_stmt in OBSOLETE_SCHEMA_DOC_DROPS:
            self._run_schema(drop_stmt)

        def _delete_legacy(tx: Any) -> int:
            rec = tx.run(
                """
                MATCH (d:SchemaDocument)
                WITH collect(d) AS docs, count(d) AS deleted_count
                FOREACH (n IN docs | DETACH DELETE n)
                RETURN deleted_count
                """
            ).single()
            return int(rec["deleted_count"]) if rec else 0

        deleted_docs = self._run_write(_delete_legacy)
        report = self.verify_in_node_integrity()
        report["copied_from_legacy"] = copied
        report["deleted_schema_documents"] = deleted_docs
        return report

    def _to_similarity(self, raw_score: float) -> float:
        if self.similarity_function == "cosine":
            # Neo4j vector cosine score is (1 + cos_sim) / 2 in [0, 1].
            return max(0.0, min(1.0, 2.0 * raw_score - 1.0))
        return max(0.0, min(1.0, raw_score))

    def query_similar_tables(
        self,
        query_embedding: list[float],
        top_k: int = 6,
    ) -> list[dict[str, Any]]:
        """Query the Table vector index directly."""
        if not query_embedding:
            raise Neo4jVectorStoreError("Query embedding cannot be empty.")

        query_vec = [float(v) for v in query_embedding]
        k = max(1, int(top_k))

        def _search(tx: Any) -> list[dict[str, Any]]:
            rows = []
            for rec in tx.run(
                TABLE_VECTOR_QUERY_CYPHER,
                index_name=self.table_index_name,
                top_k=k,
                query_embedding=query_vec,
            ):
                row = dict(rec)
                row["similarity"] = self._to_similarity(float(row.get("raw_score") or 0.0))
                rows.append(row)
            return rows

        try:
            return self._run_read(_search)
        except Neo4jConnectionError as exc:
            raise Neo4jVectorStoreError(
                f"Table vector search failed on '{self.table_index_name}': {exc}"
            ) from exc

    def query_similar_columns(
        self,
        query_embedding: list[float],
        top_k: int = 8,
    ) -> list[dict[str, Any]]:
        """Query the Column vector index directly."""
        if not query_embedding:
            raise Neo4jVectorStoreError("Query embedding cannot be empty.")

        query_vec = [float(v) for v in query_embedding]
        k = max(1, int(top_k))

        def _search(tx: Any) -> list[dict[str, Any]]:
            rows = []
            for rec in tx.run(
                COLUMN_VECTOR_QUERY_CYPHER,
                index_name=self.column_index_name,
                top_k=k,
                query_embedding=query_vec,
            ):
                row = dict(rec)
                row["similarity"] = self._to_similarity(float(row.get("raw_score") or 0.0))
                rows.append(row)
            return rows

        try:
            return self._run_read(_search)
        except Neo4jConnectionError as exc:
            raise Neo4jVectorStoreError(
                f"Column vector search failed on '{self.column_index_name}': {exc}"
            ) from exc

    def query_similar_documents(
        self,
        query_embedding: list[float],
        top_k: int = 8,
        document_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search Table and/or Column vector indexes and return unified ranked hits."""
        if document_type == "table":
            return self.query_similar_tables(query_embedding, top_k=top_k)
        if document_type == "column":
            return self.query_similar_columns(query_embedding, top_k=top_k)

        combined = self.query_similar_tables(query_embedding, top_k=top_k) + self.query_similar_columns(
            query_embedding, top_k=top_k
        )
        combined.sort(key=lambda r: r.get("similarity", 0.0), reverse=True)
        return combined[: max(1, int(top_k))]

    def verify_in_node_integrity(
        self,
        expected_table_count: int = 15,
        expected_column_count: int = 105,
        expected_dimension: int = DEFAULT_EMBEDDING_DIMENSION,
    ) -> dict[str, Any]:
        """Verify 15 Table + 105 Column embedded nodes, 0 SchemaDocument/DESCRIBES, and ONLINE indexes."""

        def _verify(tx: Any) -> dict[str, Any]:
            counts = dict(
                tx.run(
                    """
                    RETURN count{(t:Table)} AS table_nodes,
                           count{(c:Column)} AS column_nodes,
                           count{(t:Table) WHERE t.embedding IS NOT NULL} AS embedded_tables,
                           count{(c:Column) WHERE c.embedding IS NOT NULL} AS embedded_columns,
                           count{(:Table)-[:HAS_COLUMN]->(:Column)} AS has_column_rels,
                           count{(:Column)-[:REFERENCES]->(:Column)} AS references_rels,
                           count{(d:SchemaDocument)} AS schema_doc_nodes,
                           count{()-[:DESCRIBES]->()} AS describes_rels
                    """
                ).single()
            )
            bad_tables = [
                dict(r)
                for r in tx.run(
                    "MATCH (t:Table) WHERE t.embedding IS NULL OR size(t.embedding) <> $dim "
                    "RETURN t.id AS id, size(t.embedding) AS dim",
                    dim=expected_dimension,
                )
            ]
            bad_cols = [
                dict(r)
                for r in tx.run(
                    "MATCH (c:Column) WHERE c.embedding IS NULL OR size(c.embedding) <> $dim "
                    "RETURN c.id AS id, size(c.embedding) AS dim",
                    dim=expected_dimension,
                )
            ]
            return {"counts": counts, "bad_tables": bad_tables, "bad_cols": bad_cols}

        result = self._run_read(_verify)
        counts = result["counts"]

        if result["bad_tables"] or result["bad_cols"]:
            raise AssertionError(
                f"Invalid embedding dimensions found: tables={result['bad_tables']}, cols={result['bad_cols']}"
            )
        if counts["table_nodes"] != expected_table_count or counts["column_nodes"] != expected_column_count:
            raise AssertionError(f"Unexpected Table/Column node counts: {counts}")
        if counts["embedded_tables"] != expected_table_count or counts["embedded_columns"] != expected_column_count:
            raise AssertionError(f"Missing Table/Column embeddings: {counts}")
        if counts["schema_doc_nodes"] != 0 or counts["describes_rels"] != 0:
            raise AssertionError(f"Legacy SchemaDocument/DESCRIBES remnants detected: {counts}")
        if counts["has_column_rels"] != expected_column_count or counts["references_rels"] != 20:
            raise AssertionError(f"KG relationship counts mismatch: {counts}")

        indexes = self.get_vector_indexes_status()
        for idx_name, idx_info in indexes.items():
            if idx_info.get("state") != "ONLINE":
                raise AssertionError(f"Vector index '{idx_name}' is not ONLINE: {idx_info}")

        return {
            "counts": counts,
            "vector_indexes": indexes,
            "embedding_dimension": expected_dimension,
        }
