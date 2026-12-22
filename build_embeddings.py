"""Generate Sentence Transformer embeddings and store them directly on Neo4j Table & Column nodes."""

import sys

from embeddings.document_builder import DocumentBuildError, build_schema_documents
from embeddings.embedder import (
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingModelError,
    EmbeddingValidationError,
    SchemaEmbedder,
)
from embeddings.neo4j_vector_store import (
    DEFAULT_COLUMN_VECTOR_INDEX,
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_TABLE_VECTOR_INDEX,
    Neo4jVectorStore,
    Neo4jVectorStoreError,
)
from knowledge_graph.neo4j_connection import Neo4jConnectionManager


def main() -> int:
    """Coordinate document building, embedding generation, in-node Neo4j storage, and verification."""
    try:
        print("1. Building schema descriptions from semantic YAML files and Knowledge Graph...")
        documents = build_schema_documents()
        table_count = sum(1 for d in documents if d.metadata["document_type"] == "table")
        col_count = sum(1 for d in documents if d.metadata["document_type"] == "column")
        print(f"   Prepared {len(documents)} schema items ({table_count} tables, {col_count} columns).")

        print(f"2. Loading Sentence Transformer model '{DEFAULT_EMBEDDING_MODEL}'...")
        embedder = SchemaEmbedder(model_name=DEFAULT_EMBEDDING_MODEL)
        vectors = embedder.embed_texts([doc.text for doc in documents])
        dim = embedder.embedding_dimension or DEFAULT_EMBEDDING_DIMENSION
        print(f"   Generated {len(vectors)} embeddings (dimension={dim}).")

        print(
            f"3. Storing embeddings directly on Neo4j Table & Column nodes "
            f"(indexes: '{DEFAULT_TABLE_VECTOR_INDEX}', '{DEFAULT_COLUMN_VECTOR_INDEX}')..."
        )
        with Neo4jConnectionManager() as conn:
            store = Neo4jVectorStore(
                neo4j_conn=conn,
                table_index_name=DEFAULT_TABLE_VECTOR_INDEX,
                column_index_name=DEFAULT_COLUMN_VECTOR_INDEX,
                embedding_model=embedder.model_name,
                embedding_dimension=dim,
            )
            updated = store.upsert_embeddings(documents, vectors, ensure_indexes=True)
            print(f"   Updated {updated} Table/Column nodes with embeddings.")

            print("4. Verifying in-node Neo4j vector indexes and counts...")
            summary = store.verify_in_node_integrity(
                expected_table_count=table_count,
                expected_column_count=col_count,
                expected_dimension=dim,
            )

        counts = summary["counts"]
        print("\nNEO4J IN-NODE VECTOR STORAGE & VALIDATION PASSED:")
        for idx_name, idx_info in summary["vector_indexes"].items():
            print(f"  - Vector index '{idx_name}': {idx_info['state']}")
        print(f"  - Embedding model:    {embedder.model_name}")
        print(f"  - Vector dimension:   {summary['embedding_dimension']}")
        print(f"  - Embedded Tables:    {counts['embedded_tables']} / {counts['table_nodes']}")
        print(f"  - Embedded Columns:   {counts['embedded_columns']} / {counts['column_nodes']}")
        print(f"  - SchemaDocuments:    {counts['schema_doc_nodes']} (removed)")
        print(f"  - DESCRIBES rels:     {counts['describes_rels']} (removed)")
        print(f"  - HAS_COLUMN rels:    {counts['has_column_rels']}")
        print(f"  - REFERENCES rels:    {counts['references_rels']}")
        return 0
    except (
        FileNotFoundError,
        DocumentBuildError,
        EmbeddingModelError,
        EmbeddingValidationError,
        Neo4jVectorStoreError,
        AssertionError,
    ) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
