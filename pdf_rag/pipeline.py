"""Unified PDF ingestion, storage, listing, deletion, and retrieval service."""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import re
import threading
from pathlib import Path
from typing import Any, Callable

from embeddings.embedder import SchemaEmbedder
from pdf_rag.chunk_storage_service import delete_chunk_folders, save_chunks_to_files
from pdf_rag.chunking_service import process_pages
from pdf_rag.config import PDFStorageSettings, load_pdf_settings
from pdf_rag.pdf_service import extract_pdf
from pdf_rag.query_planner import plan_query
from pdf_rag.reranker import PDFReranker
from pdf_rag.retrieval_service import PDFRetrievalResult, retrieve_chunks
from pdf_rag.summary_service import (
    delete_summary,
    generate_document_summaries,
    load_all_summaries,
)
from pdf_rag.vector_store import PDFVectorStore

logger = logging.getLogger(__name__)

_DOC_ID_RE = re.compile(r"^[a-f0-9]{16}$")
_MANIFEST_NAME = "manifest.json"

ProgressCallback = Callable[[str, str, dict[str, Any]], None]


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _validate_doc_id(document_id: str) -> str:
    cleaned = str(document_id or "").strip().lower()
    if not _DOC_ID_RE.match(cleaned):
        raise ValueError(f"Invalid document_id '{document_id}'. Expected 16 lowercase hex chars.")
    return cleaned


class PDFRAGService:
    """Manages original PDF files, ChromaDB persistence, SHA-256 deduplication, and hybrid retrieval."""

    def __init__(
        self,
        *,
        settings: PDFStorageSettings | None = None,
        embedder: SchemaEmbedder | None = None,
        embedder_factory: Callable[[], SchemaEmbedder] | None = None,
        vector_store: PDFVectorStore | None = None,
        reranker: PDFReranker | None = None,
    ) -> None:
        self.settings = settings or load_pdf_settings()
        self.settings.ensure_dirs()
        self._embedder = embedder
        self._embedder_factory = embedder_factory
        self._vector_store = vector_store
        self._reranker = reranker
        self._manifest_lock = threading.Lock()
        self._embedder_lock = threading.Lock()
        self._ingest_semaphore = threading.Semaphore(max(1, int(self.settings.max_concurrent_ingests)))
        self._doc_locks_guard = threading.Lock()
        self._doc_locks: dict[str, threading.Lock] = {}
        self._manifest_path = self.settings.storage_dir / _MANIFEST_NAME

        if self.settings.is_ephemeral_warning:
            logger.warning(
                "PDF_STORAGE_DIR is not set in production; local filesystem storage on Render is ephemeral."
            )

    def _get_doc_lock(self, document_id: str) -> threading.Lock:
        with self._doc_locks_guard:
            lock = self._doc_locks.get(document_id)
            if lock is None:
                lock = threading.Lock()
                self._doc_locks[document_id] = lock
            return lock

    def _get_embedder(self) -> SchemaEmbedder:
        if self._embedder is None:
            with self._embedder_lock:
                if self._embedder is None:
                    if self._embedder_factory is not None:
                        self._embedder = self._embedder_factory()
                    else:
                        self._embedder = SchemaEmbedder(model_name=self.settings.embedding_model)
        return self._embedder

    def get_vector_store(self) -> PDFVectorStore:
        if self._vector_store is None:
            self._vector_store = PDFVectorStore(
                chroma_dir=self.settings.chroma_dir,
                embedder=self._embedder,
                embedder_factory=self._get_embedder,
                collection_name=self.settings.collection_name,
                query_instruction=self.settings.query_instruction,
            )
        return self._vector_store

    def get_reranker(self) -> PDFReranker:
        if self._reranker is None:
            self._reranker = PDFReranker(
                enabled=self.settings.reranker_enabled,
                model_name=self.settings.reranker_model,
            )
        return self._reranker

    def _load_manifest(self) -> dict[str, dict[str, Any]]:
        if not self._manifest_path.exists():
            return {}
        try:
            data = json.loads(self._manifest_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_manifest(self, manifest: dict[str, dict[str, Any]]) -> None:
        self.settings.storage_dir.mkdir(parents=True, exist_ok=True)
        tmp = self._manifest_path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            tmp.replace(self._manifest_path)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    def ingest_pdf(
        self,
        *,
        file_content: bytes,
        filename: str,
        overwrite_duplicate: bool = False,
        progress_callback: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """Validate, deduplicate by SHA-256, extract, chunk, embed, and persist a single PDF."""
        safe_name = Path(filename or "document.pdf").name
        if Path(safe_name).suffix.lower() != ".pdf":
            raise ValueError(f"Only PDF files are allowed (got '{safe_name}').")
        if not file_content:
            raise ValueError(f"Uploaded PDF '{safe_name}' is empty.")
        if not file_content.startswith(b"%PDF"):
            raise ValueError(f"File '{safe_name}' is not a valid PDF document.")
        if len(file_content) > self.settings.max_file_bytes:
            limit_mb = self.settings.max_file_bytes / (1024 * 1024)
            raise ValueError(f"PDF '{safe_name}' exceeds maximum allowed size ({limit_mb:.1f} MB).")

        document_id = hashlib.sha256(file_content).hexdigest()[:16]
        doc_lock = self._get_doc_lock(document_id)
        with self._ingest_semaphore:
            with doc_lock:
                return self._ingest_pdf_locked(
                    document_id=document_id,
                    safe_name=safe_name,
                    file_content=file_content,
                    overwrite_duplicate=overwrite_duplicate,
                    progress_callback=progress_callback,
                )

    def _ingest_pdf_locked(
        self,
        *,
        document_id: str,
        safe_name: str,
        file_content: bytes,
        overwrite_duplicate: bool = False,
        progress_callback: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        if progress_callback:
            progress_callback(
                "pdf.upload_accepted",
                "running",
                {
                    "document_id": document_id,
                    "filename": safe_name,
                    "size_bytes": len(file_content),
                },
            )

        store = self.get_vector_store()
        if not overwrite_duplicate and store.has_document(document_id):
            with self._manifest_lock:
                meta = self._load_manifest().get(document_id) or {}
            if progress_callback:
                progress_callback(
                    "pdf.upload_completed",
                    "completed",
                    {
                        "document_id": document_id,
                        "filename": safe_name,
                        "status": "duplicate",
                    },
                )
            return {
                "status": "duplicate",
                "document_id": document_id,
                "filename": str(meta.get("filename") or safe_name),
                "page_count": int(meta.get("page_count") or 0),
                "chunk_count": int(meta.get("chunk_count") or 0),
                "extraction_methods": list(meta.get("extraction_methods") or []),
                "size_bytes": len(file_content),
                "message": "PDF with identical SHA-256 content is already indexed.",
            }

        self.settings.ensure_dirs()
        file_path = self.settings.uploads_dir / f"{document_id}.pdf"
        existed_before = file_path.exists()
        wrote_file = False
        wrote_summary = False
        wrote_chunks = False
        started_indexing = False

        try:
            extracted_pages = extract_pdf(
                file_content=file_content,
                filename=safe_name,
                document_id=document_id,
                gemini_api_key=self.settings.gemini_api_key,
                tesseract_cmd=self.settings.tesseract_cmd,
                progress_callback=progress_callback,
            )
            if not extracted_pages:
                raise ValueError(f"No readable text found in '{safe_name}'.")

            chunks = process_pages(extracted_pages)
            if not chunks:
                raise ValueError(f"No text chunks could be created from '{safe_name}'.")

            # Persist original PDF only after extraction and chunking succeed (avoids orphan writes on failure/OOM).
            if not existed_before or overwrite_duplicate:
                file_path.write_bytes(file_content)
                wrote_file = True

            # Build hierarchical 10-page section summaries & Master Summary Card (matching Intelligent-RAG).
            doc_summary = generate_document_summaries(
                summaries_path=self.settings.resolved_summaries_path(),
                extracted_pages=extracted_pages,
                filename=safe_name,
                document_id=document_id,
                gemini_api_key=self.settings.gemini_api_key,
            )
            wrote_summary = True
            page_count = len(extracted_pages)
            methods = sorted({str(p.get("extraction_method") or "digital") for p in extracted_pages})
            del extracted_pages
            if progress_callback:
                progress_callback(
                    "pdf.summary_completed",
                    "completed",
                    {
                        "document_id": document_id,
                        "filename": safe_name,
                        "sections": len(doc_summary.get("sections") or []),
                    },
                )

            if self.settings.persist_chunk_files:
                save_chunks_to_files(
                    chunks_dir=self.settings.resolved_chunks_dir(),
                    chunks=chunks,
                    original_filename=safe_name,
                    document_id=document_id,
                )
                wrote_chunks = True

            if progress_callback:
                progress_callback(
                    "pdf.chunking_completed",
                    "completed",
                    {
                        "document_id": document_id,
                        "filename": safe_name,
                        "chunk_count": len(chunks),
                        "page_count": page_count,
                    },
                )

            started_indexing = True
            stored_count = store.store_chunks(
                chunks,
                replace_existing=overwrite_duplicate,
                progress_callback=progress_callback,
            )
            del chunks
            record = {
                "document_id": document_id,
                "filename": safe_name,
                "page_count": page_count,
                "chunk_count": stored_count,
                "extraction_methods": methods,
                "size_bytes": len(file_content),
                "uploaded_at": _utc_now_iso(),
            }
            with self._manifest_lock:
                manifest = self._load_manifest()
                manifest[document_id] = record
                self._save_manifest(manifest)

            if progress_callback:
                progress_callback(
                    "pdf.upload_completed",
                    "completed",
                    {
                        "document_id": document_id,
                        "filename": safe_name,
                        "status": "indexed",
                        "chunk_count": stored_count,
                        "page_count": page_count,
                    },
                )
            return {
                "status": "indexed",
                **record,
                "message": "PDF uploaded and indexed successfully.",
            }
        except Exception as exc:
            if started_indexing and not overwrite_duplicate:
                try:
                    store.delete_document(document_id)
                except Exception as cleanup_exc:
                    logger.warning(
                        "Failed cleaning up partial vectors for %s (%s).",
                        document_id,
                        type(cleanup_exc).__name__,
                    )
            if wrote_file and not existed_before:
                file_path.unlink(missing_ok=True)
            if wrote_summary and not overwrite_duplicate:
                delete_summary(self.settings.resolved_summaries_path(), document_id)
            if wrote_chunks and not overwrite_duplicate:
                delete_chunk_folders(self.settings.resolved_chunks_dir(), document_id)
            if progress_callback:
                progress_callback(
                    "pdf.upload_failed",
                    "failed",
                    {
                        "document_id": document_id,
                        "filename": safe_name,
                        "error": type(exc).__name__,
                    },
                )
            raise

    def list_documents(self) -> list[dict[str, Any]]:
        """List indexed PDFs combining ChromaDB vector stats with manifest upload metadata."""
        indexed = self.get_vector_store().list_documents()
        with self._manifest_lock:
            manifest = self._load_manifest()

        docs: list[dict[str, Any]] = []
        for item in indexed:
            doc_id = str(item.get("document_id") or "")
            meta = manifest.get(doc_id) or {}
            docs.append(
                {
                    "document_id": doc_id,
                    "filename": str(item.get("filename") or meta.get("filename") or f"{doc_id}.pdf"),
                    "page_count": int(item.get("page_count") or meta.get("page_count") or 0),
                    "chunk_count": int(item.get("chunk_count") or 0),
                    "extraction_methods": list(
                        item.get("extraction_methods") or meta.get("extraction_methods") or ["digital"]
                    ),
                    "size_bytes": int(meta.get("size_bytes") or 0),
                    "uploaded_at": meta.get("uploaded_at"),
                }
            )
        docs.sort(key=lambda d: str(d.get("filename") or "").lower())
        return docs

    def delete_document(self, document_id: str) -> dict[str, Any]:
        """Safely delete ChromaDB vectors, original PDF file, and manifest entry."""
        safe_id = _validate_doc_id(document_id)
        with self._get_doc_lock(safe_id):
            deleted_chunks = self.get_vector_store().delete_document(safe_id)
            delete_summary(self.settings.resolved_summaries_path(), safe_id)
            delete_chunk_folders(self.settings.resolved_chunks_dir(), safe_id)
            pdf_path = self.settings.uploads_dir / f"{safe_id}.pdf"
            file_existed = pdf_path.exists()
            pdf_path.unlink(missing_ok=True)
            with self._manifest_lock:
                manifest = self._load_manifest()
                removed_meta = manifest.pop(safe_id, None)
                if removed_meta is not None:
                    self._save_manifest(manifest)

        if deleted_chunks == 0 and not file_existed and removed_meta is None:
            raise FileNotFoundError(f"PDF document '{safe_id}' not found.")

        return {
            "deleted": True,
            "document_id": safe_id,
            "deleted_chunks": deleted_chunks,
        }

    def cleanup_orphans(self) -> dict[str, int]:
        """Remove orphaned upload PDFs and stale manifest entries that have no indexed ChromaDB vectors."""
        indexed_ids = {
            str(item.get("document_id") or "")
            for item in self.get_vector_store().list_documents()
            if item.get("document_id")
        }
        removed_files = 0
        if self.settings.uploads_dir.exists():
            for pdf_file in self.settings.uploads_dir.glob("*.pdf"):
                stem = pdf_file.stem.lower()
                if stem not in indexed_ids:
                    pdf_file.unlink(missing_ok=True)
                    removed_files += 1

        removed_manifest = 0
        with self._manifest_lock:
            manifest = self._load_manifest()
            stale_keys = [k for k in manifest.keys() if k not in indexed_ids]
            for k in stale_keys:
                manifest.pop(k, None)
                removed_manifest += 1
            if stale_keys:
                self._save_manifest(manifest)

        removed_summaries = 0
        summaries_path = self.settings.resolved_summaries_path()
        for entry in list(load_all_summaries(summaries_path)):
            doc_id = str(entry.get("document_id") or "")
            if doc_id and doc_id not in indexed_ids:
                if delete_summary(summaries_path, doc_id):
                    removed_summaries += 1

        removed_chunk_folders = 0
        chunks_dir = self.settings.resolved_chunks_dir()
        if chunks_dir.exists():
            indexed_prefixes = {i[:8] for i in indexed_ids if len(i) >= 8}
            for folder in chunks_dir.iterdir():
                if folder.is_dir() and "_" in folder.name:
                    suffix = folder.name.rsplit("_", 1)[-1]
                    if len(suffix) == 8 and suffix not in indexed_prefixes:
                        import shutil

                        shutil.rmtree(folder, ignore_errors=True)
                        removed_chunk_folders += 1

        return {
            "removed_orphan_files": removed_files,
            "removed_stale_manifest_entries": removed_manifest,
            "removed_orphan_summaries": removed_summaries,
            "removed_orphan_chunk_folders": removed_chunk_folders,
        }

    def retrieve(
        self,
        *,
        query: str,
        top_k: int = 5,
        document_ids: list[str] | None = None,
        filename: str | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> PDFRetrievalResult:
        """Search indexed PDFs using Intelligent-RAG query planner, hierarchical routing, BM25+vector, and reranker."""
        clean_ids: list[str] | None = None
        if document_ids:
            clean_ids = [_validate_doc_id(d) for d in document_ids if d and d.strip()]

        search_queries: list[str] | None = None
        targets: list[dict[str, Any]] | None = None
        eff_top_k = max(1, min(int(top_k), 40))

        # Run Gemini query planner & hierarchical summary routing when GEMINI_API_KEY is configured
        # and the caller did not already restrict to explicit document_ids.
        if self.settings.gemini_api_key and not clean_ids and not filename:
            summaries = load_all_summaries(self.settings.resolved_summaries_path())
            plan = plan_query(
                query,
                document_summaries=summaries or None,
                default_top_k=eff_top_k,
                gemini_api_key=self.settings.gemini_api_key,
            )
            search_queries = plan.sub_queries or [plan.rewritten_query]
            eff_top_k = max(eff_top_k, plan.top_k) if plan.top_k else eff_top_k
            targets = [t.model_dump() for t in plan.targets] if plan.targets else None
            if progress_callback:
                progress_callback(
                    "pdf.query_planned",
                    "completed",
                    {
                        "sub_queries": len(search_queries),
                        "targets": len(targets or []),
                        "top_k": eff_top_k,
                    },
                )

        return retrieve_chunks(
            query=query,
            vector_store=self.get_vector_store(),
            reranker=self.get_reranker(),
            top_k=eff_top_k,
            document_ids=clean_ids,
            targets=targets,
            search_queries=search_queries,
            filename=filename,
            progress_callback=progress_callback,
        )

