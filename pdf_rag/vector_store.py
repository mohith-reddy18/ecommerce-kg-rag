"""Persistent ChromaDB vector store reusing SchemaEmbedder (zero duplicate embedding weights)."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Callable

from embeddings.embedder import SchemaEmbedder
from pdf_rag.config import DEFAULT_CHROMA_COLLECTION

logger = logging.getLogger(__name__)


DEFAULT_CHROMA_UPSERT_BATCH_SIZE = 32


def _build_chunk_id(metadata: dict[str, Any]) -> str:
    doc_key = metadata.get("document_id") or metadata["filename"]
    return f"{doc_key}_{metadata['page_number']}_{metadata['chunk_index']}"


class PDFVectorStore:
    """Thread-safe persistent ChromaDB collection strictly separate from Neo4j vector indexes."""

    def __init__(
        self,
        *,
        chroma_dir: Path,
        embedder: SchemaEmbedder | None = None,
        embedder_factory: Callable[[], SchemaEmbedder] | None = None,
        collection_name: str = DEFAULT_CHROMA_COLLECTION,
        query_instruction: str = "",
    ) -> None:
        self.chroma_dir = Path(chroma_dir)
        self.collection_name = collection_name
        self.query_instruction = query_instruction or ""
        self._embedder = embedder
        self._embedder_factory = embedder_factory
        self._lock = threading.Lock()
        self._client: Any | None = None
        self._collection: Any | None = None

    def _get_embedder(self) -> SchemaEmbedder:
        """Load the embedding model lazily only for store_chunks() / embed_query() — never for listing/deleting."""
        if self._embedder is None:
            if self._embedder_factory is not None:
                self._embedder = self._embedder_factory()
            else:
                self._embedder = SchemaEmbedder()
        return self._embedder

    def _get_collection(self) -> Any:
        if self._collection is not None:
            return self._collection
        with self._lock:
            if self._collection is not None:
                return self._collection
            import chromadb

            self.chroma_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.chroma_dir))
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            return self._collection

    def count(self) -> int:
        return int(self._get_collection().count())

    def has_document(self, document_id: str) -> bool:
        """Check whether a SHA-256 document_id is already indexed in ChromaDB."""
        res = self._get_collection().get(where={"document_id": document_id}, include=[])
        return bool(res.get("ids"))

    def store_chunks(
        self,
        chunks: list[dict[str, Any]],
        *,
        replace_existing: bool = True,
        progress_callback: Callable[[str, str, dict[str, Any]], None] | None = None,
    ) -> int:
        """Embed and upsert chunks in bounded batches via shared SchemaEmbedder to cap peak RAM."""
        if not chunks:
            return 0

        collection = self._get_collection()
        first_meta = chunks[0]["metadata"]
        doc_id = first_meta.get("document_id")
        filename = str(first_meta.get("filename") or "")
        total_chunks = len(chunks)

        if progress_callback:
            progress_callback(
                "pdf.embedding_started",
                "running",
                {"filename": filename, "document_id": doc_id, "chunks": total_chunks},
            )
        if progress_callback:
            progress_callback(
                "pdf.indexing_started",
                "running",
                {"filename": filename, "document_id": doc_id, "chunks": total_chunks},
            )

        embedder = self._get_embedder()
        dim = 0
        with self._lock:
            if replace_existing:
                if doc_id is not None:
                    collection.delete(where={"document_id": doc_id})
                else:
                    collection.delete(where={"filename": filename})

            for start in range(0, total_chunks, DEFAULT_CHROMA_UPSERT_BATCH_SIZE):
                batch = chunks[start : start + DEFAULT_CHROMA_UPSERT_BATCH_SIZE]
                batch_texts = [chunk["text"] for chunk in batch]
                batch_embeddings = embedder.embed_texts(batch_texts)
                if not dim and batch_embeddings:
                    dim = len(batch_embeddings[0])
                batch_ids = [_build_chunk_id(chunk["metadata"]) for chunk in batch]
                batch_metas = [chunk["metadata"] for chunk in batch]
                collection.upsert(
                    ids=batch_ids,
                    documents=batch_texts,
                    embeddings=batch_embeddings,
                    metadatas=batch_metas,
                )
                del batch, batch_texts, batch_embeddings, batch_ids, batch_metas

        if progress_callback:
            progress_callback(
                "pdf.embedding_completed",
                "completed",
                {
                    "filename": filename,
                    "document_id": doc_id,
                    "chunks": total_chunks,
                    "dimension": dim,
                },
            )
        if progress_callback:
            progress_callback(
                "pdf.indexing_completed",
                "completed",
                {"filename": filename, "document_id": doc_id, "stored_chunks": total_chunks},
            )
        return total_chunks

    def query(
        self,
        *,
        query_embedding: list[float],
        n_results: int,
        where_filter: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        collection = self._get_collection()
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": max(1, int(n_results)),
            "include": ["documents", "metadatas", "distances"],
        }
        if where_filter:
            kwargs["where"] = where_filter
        return collection.query(**kwargs)

    def matching_count(self, where_filter: dict[str, Any] | None = None) -> int:
        collection = self._get_collection()
        if where_filter:
            ids = collection.get(where=where_filter, include=[]).get("ids") or []
            return len(ids)
        return int(collection.count())

    def embed_query(self, query: str) -> list[float]:
        """Generate a normalized query vector (with Intelligent-RAG BGE query prefix when applicable)."""
        prompt_text = f"{self.query_instruction}{query}" if self.query_instruction else query
        return self._get_embedder().embed_texts([prompt_text])[0]

    def list_documents(self) -> list[dict[str, Any]]:
        """Return summary metadata for every indexed document in ChromaDB."""
        records = self._get_collection().get(include=["metadatas"])
        documents: dict[str, dict[str, Any]] = {}

        for metadata in records.get("metadatas") or []:
            if not metadata:
                continue
            doc_key = str(metadata.get("document_id") or metadata.get("filename") or "unknown")
            entry = documents.setdefault(
                doc_key,
                {
                    "document_id": metadata.get("document_id"),
                    "filename": metadata.get("filename"),
                    "chunk_count": 0,
                    "_pages": set(),
                    "_methods": set(),
                },
            )
            entry["chunk_count"] += 1
            if metadata.get("page_number") is not None:
                entry["_pages"].add(int(metadata["page_number"]))
            if metadata.get("extraction_method"):
                entry["_methods"].add(str(metadata["extraction_method"]))

        result: list[dict[str, Any]] = []
        for entry in documents.values():
            result.append(
                {
                    "document_id": entry["document_id"],
                    "filename": entry["filename"],
                    "chunk_count": entry["chunk_count"],
                    "page_count": len(entry["_pages"]),
                    "extraction_methods": sorted(entry["_methods"]),
                }
            )
        result.sort(key=lambda d: str(d.get("filename") or "").lower())
        return result

    def delete_document(self, identifier: str) -> int:
        """Delete all stored chunks for a document_id (or filename) and return removed count."""
        collection = self._get_collection()
        with self._lock:
            existing = collection.get(where={"document_id": identifier}, include=[])
            ids = existing.get("ids") or []
            if ids:
                collection.delete(where={"document_id": identifier})
                return len(ids)

            by_filename = collection.get(where={"filename": identifier}, include=[])
            ids = by_filename.get("ids") or []
            if ids:
                collection.delete(where={"filename": identifier})
                return len(ids)

        return 0

