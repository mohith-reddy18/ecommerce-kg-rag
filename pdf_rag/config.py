"""Separated local/production storage settings for PDF uploads and ChromaDB persistence."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from db.connection import PROJECT_ROOT
from embeddings.embedder import DEFAULT_EMBEDDING_MODEL

DEFAULT_PDF_STORAGE_DIR = PROJECT_ROOT / "data" / "pdf_storage"
DEFAULT_MAX_PDF_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB per file
DEFAULT_MAX_PDF_REQUEST_BYTES = 50 * 1024 * 1024  # 50 MB total multipart request
DEFAULT_MAX_PDF_FILES_PER_UPLOAD = 10
DEFAULT_CHROMA_COLLECTION = "pdf_documents"
DEFAULT_PDF_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def query_instruction_for_model(model_name: str) -> str:
    """Apply Intelligent-RAG's asymmetric BGE query instruction automatically for BGE models."""
    return DEFAULT_BGE_QUERY_INSTRUCTION if "bge" in (model_name or "").lower() else ""


@dataclass(frozen=True)
class PDFStorageSettings:
    """Configuration keeping original PDFs, chunk JSONs, summaries, ChromaDB vectors, and Neo4j separate."""

    storage_dir: Path
    uploads_dir: Path
    chroma_dir: Path
    chunks_dir: Path | None = None
    summaries_path: Path | None = None
    collection_name: str = DEFAULT_CHROMA_COLLECTION
    embedding_model: str = DEFAULT_PDF_EMBEDDING_MODEL
    query_instruction: str = DEFAULT_BGE_QUERY_INSTRUCTION
    max_file_bytes: int = DEFAULT_MAX_PDF_UPLOAD_BYTES
    max_request_bytes: int = DEFAULT_MAX_PDF_REQUEST_BYTES
    max_files_per_upload: int = DEFAULT_MAX_PDF_FILES_PER_UPLOAD
    reranker_enabled: bool = True
    reranker_model: str = DEFAULT_RERANKER_MODEL
    persist_chunk_files: bool = True
    max_concurrent_ingests: int = 2
    tesseract_cmd: str | None = None
    gemini_api_key: str | None = field(default=None, repr=False)
    is_ephemeral_warning: bool = False

    def resolved_chunks_dir(self) -> Path:
        return self.chunks_dir if self.chunks_dir is not None else (self.storage_dir / "chunks")

    def resolved_summaries_path(self) -> Path:
        return (
            self.summaries_path
            if self.summaries_path is not None
            else (self.storage_dir / "document_summaries.json")
        )

    def ensure_dirs(self) -> None:
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        if self.persist_chunk_files:
            self.resolved_chunks_dir().mkdir(parents=True, exist_ok=True)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def load_pdf_settings() -> PDFStorageSettings:
    """Load PDF RAG storage and model settings from environment with safe local defaults."""
    is_render = os.environ.get("RENDER", "").strip().lower() == "true"
    is_prod = os.environ.get("APP_ENV", "").strip().lower() == "production" or is_render

    raw_base = (os.environ.get("PDF_STORAGE_DIR") or "").strip()
    storage_dir = Path(raw_base) if raw_base else DEFAULT_PDF_STORAGE_DIR
    if not storage_dir.is_absolute():
        storage_dir = (PROJECT_ROOT / storage_dir).resolve()

    raw_uploads = (os.environ.get("PDF_UPLOADS_DIR") or "").strip()
    uploads_dir = Path(raw_uploads) if raw_uploads else (storage_dir / "uploads")
    if not uploads_dir.is_absolute():
        uploads_dir = (PROJECT_ROOT / uploads_dir).resolve()

    raw_chroma = (os.environ.get("PDF_CHROMA_DIR") or "").strip()
    chroma_dir = Path(raw_chroma) if raw_chroma else (storage_dir / "chroma_db")
    if not chroma_dir.is_absolute():
        chroma_dir = (PROJECT_ROOT / chroma_dir).resolve()

    raw_chunks = (os.environ.get("PDF_CHUNKS_DIR") or "").strip()
    chunks_dir = Path(raw_chunks) if raw_chunks else (storage_dir / "chunks")
    if not chunks_dir.is_absolute():
        chunks_dir = (PROJECT_ROOT / chunks_dir).resolve()

    raw_summaries = (os.environ.get("PDF_SUMMARIES_PATH") or "").strip()
    summaries_path = Path(raw_summaries) if raw_summaries else (storage_dir / "document_summaries.json")
    if not summaries_path.is_absolute():
        summaries_path = (PROJECT_ROOT / summaries_path).resolve()

    # Load root .env once if GEMINI_API_KEY isn't already exported in shell env.
    if "GEMINI_API_KEY" not in os.environ:
        env_path = PROJECT_ROOT / ".env"
        if env_path.exists():
            try:
                from dotenv import load_dotenv

                load_dotenv(env_path, override=False)
            except ImportError:
                pass

    # Match Intelligent-RAG's BGE-small-en-v1.5 locally; default to the shared Neo4j MiniLM model on Render
    # so unsynced Render services cannot accidentally load two 384-dim ONNX models into 512 MB RAM.
    default_embed_model = DEFAULT_EMBEDDING_MODEL if is_render else DEFAULT_PDF_EMBEDDING_MODEL
    pdf_embed_model = (os.environ.get("PDF_EMBEDDING_MODEL") or default_embed_model).strip() or default_embed_model

    # Disable heavy CrossEncoder by default on memory-constrained Render unless explicitly opted in.
    default_rerank = not is_render
    reranker_enabled = _env_bool("PDF_RERANKER_ENABLED", default_rerank)

    # Skip redundant write-only per-chunk JSON mirrors on Render's ephemeral disk by default.
    persist_chunk_files = _env_bool("PDF_PERSIST_CHUNK_FILES", not is_render)

    # Serialize memory-intensive PDF ingestion on Render Free to prevent concurrent peak-RAM spikes.
    default_concurrency = 1 if is_render else 2
    try:
        max_concurrent_ingests = max(
            1, int(os.environ.get("PDF_MAX_CONCURRENT_INGESTS", str(default_concurrency)))
        )
    except ValueError:
        max_concurrent_ingests = default_concurrency

    # Warn if running on Render without an explicit mounted persistent disk path.
    ephemeral_warning = is_prod and not raw_base

    return PDFStorageSettings(
        storage_dir=storage_dir,
        uploads_dir=uploads_dir,
        chroma_dir=chroma_dir,
        chunks_dir=chunks_dir,
        summaries_path=summaries_path,
        collection_name=(os.environ.get("PDF_CHROMA_COLLECTION") or DEFAULT_CHROMA_COLLECTION).strip()
        or DEFAULT_CHROMA_COLLECTION,
        embedding_model=pdf_embed_model,
        query_instruction=query_instruction_for_model(pdf_embed_model),
        max_file_bytes=max(1024, int(os.environ.get("MAX_PDF_UPLOAD_BYTES", str(DEFAULT_MAX_PDF_UPLOAD_BYTES)))),
        max_request_bytes=max(
            1024, int(os.environ.get("MAX_PDF_REQUEST_BYTES", str(DEFAULT_MAX_PDF_REQUEST_BYTES)))
        ),
        max_files_per_upload=max(1, int(os.environ.get("MAX_PDF_FILES_PER_UPLOAD", str(DEFAULT_MAX_PDF_FILES_PER_UPLOAD)))),
        reranker_enabled=reranker_enabled,
        reranker_model=(os.environ.get("PDF_RERANKER_MODEL") or DEFAULT_RERANKER_MODEL).strip()
        or DEFAULT_RERANKER_MODEL,
        persist_chunk_files=persist_chunk_files,
        max_concurrent_ingests=max_concurrent_ingests,
        tesseract_cmd=(os.environ.get("TESSERACT_CMD") or "").strip() or None,
        gemini_api_key=(os.environ.get("GEMINI_API_KEY") or "").strip() or None,
        is_ephemeral_warning=ephemeral_warning,
    )

