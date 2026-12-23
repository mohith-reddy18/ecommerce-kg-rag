"""Schema embeddings generation and Neo4j AuraDB in-node vector storage package."""

from embeddings.document_builder import (
    DocumentBuildError,
    SchemaDocument,
    build_schema_documents,
)
from embeddings.embedder import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_PROVIDER,
    SUPPORTED_EMBEDDING_PROVIDERS,
    EmbeddingModelError,
    EmbeddingValidationError,
    SchemaEmbedder,
    get_embedding_provider,
    validate_embeddings,
)
from embeddings.neo4j_vector_store import (
    DEFAULT_COLUMN_VECTOR_INDEX,
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_SIMILARITY_FUNCTION,
    DEFAULT_TABLE_VECTOR_INDEX,
    Neo4jVectorStore,
    Neo4jVectorStoreError,
)

__all__ = [
    "DEFAULT_COLUMN_VECTOR_INDEX",
    "DEFAULT_EMBEDDING_DIMENSION",
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_EMBEDDING_PROVIDER",
    "SUPPORTED_EMBEDDING_PROVIDERS",
    "DEFAULT_SIMILARITY_FUNCTION",
    "DEFAULT_TABLE_VECTOR_INDEX",
    "DocumentBuildError",
    "EmbeddingModelError",
    "EmbeddingValidationError",
    "Neo4jVectorStore",
    "Neo4jVectorStoreError",
    "SchemaDocument",
    "SchemaEmbedder",
    "build_schema_documents",
    "get_embedding_provider",
    "validate_embeddings",
]
