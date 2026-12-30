"""Read-only HTTP proxy adapters for PDF RAG tools (Approach B).

Delegates all PDF storage, ChromaDB vectors, embeddings, reranking, and citation logic
to the existing FastAPI backend. Adds zero ML, embedding, ChromaDB, or PDF dependencies
to business_mcp_server.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

import httpx2

from business_mcp_server.config import BusinessMCPServerSettings
from business_mcp_server.logging_utils import log_event

logger = logging.getLogger("business_mcp_server")

PDF_SEARCH_KEY_HEADER = "X-PDF-Search-Key"
_DOC_ID_RE = re.compile(r"^[a-f0-9]{16}$")
_MAX_EXCERPT_CHARS = 1200
_MAX_CITATION_EXCERPT_CHARS = 280


def _error_json(tool_name: str, error_code: str, message: str, duration_ms: float) -> str:
    return json.dumps(
        {
            "status": "error",
            "tool": tool_name,
            "error_code": error_code,
            "error": message,
            "duration_ms": round(duration_ms, 2),
        },
        ensure_ascii=False,
    )


def _read_bounded_json(
    method: str,
    url: str,
    *,
    timeout_seconds: float,
    max_bytes: int,
    headers: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Perform an HTTP request with a strict streaming response-byte ceiling."""
    with httpx2.Client(timeout=timeout_seconds) as client:
        with client.stream(method, url, headers=headers, json=json_body) as resp:
            status_code = resp.status_code
            chunks: list[bytes] = []
            total = 0
            for part in resp.iter_bytes():
                total += len(part)
                if total > max_bytes:
                    raise ValueError("response_too_large")
                chunks.append(part)
            raw = b"".join(chunks)

    if status_code >= 400:
        return status_code, {}

    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("invalid_json_object")
    return status_code, parsed


def _map_http_error(tool_name: str, status_code: int, duration_ms: float) -> str:
    if status_code == 400 or status_code == 422:
        return _error_json(tool_name, "invalid_arguments", "Invalid PDF request parameters.", duration_ms)
    if status_code in (401, 403):
        return _error_json(tool_name, "service_unavailable", "PDF backend rejected internal service authorization.", duration_ms)
    if status_code == 429:
        return _error_json(tool_name, "rate_limited", "PDF search rate limit exceeded. Please retry shortly.", duration_ms)
    return _error_json(tool_name, "service_unavailable", "PDF backend is currently unavailable. Please try again later.", duration_ms)


def list_pdf_documents_via_backend(*, settings: BusinessMCPServerSettings) -> str:
    """Call GET /api/pdfs on the existing FastAPI backend and return sanitized document metadata."""
    tool_name = "list_pdf_documents"
    t0 = time.monotonic()
    if not settings.pdf_integration_enabled:
        return _error_json(tool_name, "unavailable", "PDF RAG integration is not configured on this server.", 0.0)

    url = f"{settings.pdf_backend_base_url}/api/pdfs"
    try:
        status_code, payload = _read_bounded_json(
            "GET",
            url,
            timeout_seconds=settings.pdf_backend_timeout_seconds,
            max_bytes=settings.pdf_max_response_bytes,
        )
    except httpx2.TimeoutException:
        ms = (time.monotonic() - t0) * 1000.0
        log_event(logger, logging.WARNING, "business_mcp.pdf_timeout", tool=tool_name, duration_ms=round(ms, 2))
        return _error_json(tool_name, "timeout", "PDF backend request timed out (it may be waking from sleep).", ms)
    except ValueError as exc:
        ms = (time.monotonic() - t0) * 1000.0
        code = "response_too_large" if str(exc) == "response_too_large" else "malformed_response"
        msg = "PDF backend returned a response exceeding the allowed size." if code == "response_too_large" else "PDF backend returned an unexpected response format."
        log_event(logger, logging.ERROR, "business_mcp.pdf_bad_response", tool=tool_name, reason=code, duration_ms=round(ms, 2))
        return _error_json(tool_name, code, msg, ms)
    except (httpx2.HTTPError, OSError) as exc:
        ms = (time.monotonic() - t0) * 1000.0
        log_event(logger, logging.ERROR, "business_mcp.pdf_unavailable", tool=tool_name, error=type(exc).__name__, duration_ms=round(ms, 2))
        return _error_json(tool_name, "service_unavailable", "PDF backend is currently unreachable.", ms)

    ms = (time.monotonic() - t0) * 1000.0
    if status_code >= 400:
        log_event(logger, logging.WARNING, "business_mcp.pdf_http_error", tool=tool_name, status_code=status_code, duration_ms=round(ms, 2))
        return _map_http_error(tool_name, status_code, ms)

    raw_docs = payload.get("documents")
    if not isinstance(raw_docs, list):
        return _error_json(tool_name, "malformed_response", "PDF backend returned an invalid documents list.", ms)

    sanitized_docs: list[dict[str, Any]] = []
    for item in raw_docs[:200]:
        if not isinstance(item, dict):
            continue
        sanitized_docs.append(
            {
                "document_id": str(item.get("document_id") or "")[:32],
                "filename": str(item.get("filename") or "document.pdf")[:160],
                "page_count": int(item.get("page_count") or 0),
                "chunk_count": int(item.get("chunk_count") or 0),
                "extraction_methods": [str(m)[:32] for m in (item.get("extraction_methods") or [])[:10]],
                "size_bytes": int(item.get("size_bytes") or 0),
                "uploaded_at": item.get("uploaded_at"),
            }
        )

    log_event(logger, logging.INFO, "business_mcp.pdf_listed", tool=tool_name, count=len(sanitized_docs), duration_ms=round(ms, 2))
    return json.dumps(
        {
            "status": "ok",
            "tool": tool_name,
            "document_count": len(sanitized_docs),
            "ephemeral_storage_warning": bool(payload.get("ephemeral_storage_warning", False)),
            "documents": sanitized_docs,
            "duration_ms": round(ms, 2),
        },
        ensure_ascii=False,
    )


def search_pdf_documents_via_backend(
    *,
    settings: BusinessMCPServerSettings,
    query: str,
    top_k: int = 5,
    document_ids: list[str] | None = None,
    filename: str | None = None,
) -> str:
    """Validate inputs and proxy POST /api/pdfs/search with X-PDF-Search-Key header."""
    tool_name = "search_pdf_documents"
    t0 = time.monotonic()
    if not settings.pdf_integration_enabled:
        return _error_json(tool_name, "unavailable", "PDF RAG integration is not configured on this server.", 0.0)
    if not settings.pdf_backend_api_key:
        log_event(logger, logging.ERROR, "business_mcp.pdf_key_missing", tool=tool_name)
        return _error_json(tool_name, "service_unavailable", "PDF search internal authentication is not configured.", 0.0)

    clean_query = str(query or "").strip()
    if len(clean_query) < 2 or len(clean_query) > 500:
        return _error_json(tool_name, "invalid_arguments", "query must be between 2 and 500 characters.", 0.0)
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1 or top_k > 20:
        return _error_json(tool_name, "invalid_arguments", "top_k must be an integer between 1 and 20.", 0.0)

    clean_ids: list[str] | None = None
    if document_ids is not None:
        if not isinstance(document_ids, list) or len(document_ids) > 10:
            return _error_json(tool_name, "invalid_arguments", "document_ids must contain at most 10 entries.", 0.0)
        clean_ids = []
        for raw_id in document_ids:
            cleaned = str(raw_id or "").strip().lower()
            if not _DOC_ID_RE.match(cleaned):
                return _error_json(
                    tool_name,
                    "invalid_arguments",
                    "Each document_id must be exactly 16 lowercase hex characters.",
                    0.0,
                )
            if cleaned not in clean_ids:
                clean_ids.append(cleaned)
        if not clean_ids:
            clean_ids = None

    clean_filename: str | None = None
    if filename is not None and str(filename).strip():
        clean_filename = str(filename).strip()
        if len(clean_filename) > 160:
            return _error_json(tool_name, "invalid_arguments", "filename must be at most 160 characters.", 0.0)

    body: dict[str, Any] = {"query": clean_query, "top_k": top_k}
    if clean_ids is not None:
        body["document_ids"] = clean_ids
    if clean_filename is not None:
        body["filename"] = clean_filename

    url = f"{settings.pdf_backend_base_url}/api/pdfs/search"
    headers = {PDF_SEARCH_KEY_HEADER: settings.pdf_backend_api_key}
    try:
        status_code, payload = _read_bounded_json(
            "POST",
            url,
            timeout_seconds=settings.pdf_backend_timeout_seconds,
            max_bytes=settings.pdf_max_response_bytes,
            headers=headers,
            json_body=body,
        )
    except httpx2.TimeoutException:
        ms = (time.monotonic() - t0) * 1000.0
        log_event(logger, logging.WARNING, "business_mcp.pdf_timeout", tool=tool_name, duration_ms=round(ms, 2))
        return _error_json(tool_name, "timeout", "PDF search timed out (the backend may be waking from sleep).", ms)
    except ValueError as exc:
        ms = (time.monotonic() - t0) * 1000.0
        code = "response_too_large" if str(exc) == "response_too_large" else "malformed_response"
        msg = "PDF backend returned a response exceeding the allowed size." if code == "response_too_large" else "PDF backend returned an unexpected response format."
        log_event(logger, logging.ERROR, "business_mcp.pdf_bad_response", tool=tool_name, reason=code, duration_ms=round(ms, 2))
        return _error_json(tool_name, code, msg, ms)
    except (httpx2.HTTPError, OSError) as exc:
        ms = (time.monotonic() - t0) * 1000.0
        log_event(logger, logging.ERROR, "business_mcp.pdf_unavailable", tool=tool_name, error=type(exc).__name__, duration_ms=round(ms, 2))
        return _error_json(tool_name, "service_unavailable", "PDF backend is currently unreachable.", ms)

    ms = (time.monotonic() - t0) * 1000.0
    if status_code >= 400:
        log_event(logger, logging.WARNING, "business_mcp.pdf_http_error", tool=tool_name, status_code=status_code, duration_ms=round(ms, 2))
        return _map_http_error(tool_name, status_code, ms)

    raw_chunks = payload.get("chunks")
    raw_citations = payload.get("citations")
    if not isinstance(raw_chunks, list) or (raw_citations is not None and not isinstance(raw_citations, list)):
        return _error_json(tool_name, "malformed_response", "PDF backend returned an invalid search payload.", ms)

    chunks_out: list[dict[str, Any]] = []
    for ch in raw_chunks[:top_k]:
        if not isinstance(ch, dict):
            continue
        chunks_out.append(
            {
                "document_id": str(ch.get("document_id") or "")[:32],
                "filename": str(ch.get("filename") or "document.pdf")[:160],
                "page_number": int(ch.get("page_number") or 1),
                "extraction_method": str(ch.get("extraction_method") or "digital")[:32],
                "cosine_similarity": ch.get("cosine_similarity"),
                "bm25_score": ch.get("bm25_score"),
                "hybrid_score": ch.get("hybrid_score"),
                "rerank_score": ch.get("rerank_score"),
                "text": str(ch.get("text") or "")[:_MAX_EXCERPT_CHARS],
            }
        )

    citations_out: list[dict[str, Any]] = []
    for ct in (raw_citations or [])[:20]:
        if not isinstance(ct, dict):
            continue
        citations_out.append(
            {
                "kind": "pdf",
                "document_id": str(ct.get("document_id") or "")[:32],
                "filename": str(ct.get("filename") or "document.pdf")[:160],
                "page_number": int(ct.get("page_number") or 1),
                "extraction_method": str(ct.get("extraction_method") or "digital")[:32],
                "score": float(ct.get("score") or 0.0),
                "excerpt": str(ct.get("excerpt") or "")[:_MAX_CITATION_EXCERPT_CHARS],
            }
        )

    log_event(
        logger,
        logging.INFO,
        "business_mcp.pdf_searched",
        tool=tool_name,
        chunk_count=len(chunks_out),
        citation_count=len(citations_out),
        reranked=bool(payload.get("reranked", False)),
        duration_ms=round(ms, 2),
    )
    return json.dumps(
        {
            "status": "ok",
            "tool": tool_name,
            "untrusted_source": True,
            "query": clean_query,
            "chunk_count": len(chunks_out),
            "reranked": bool(payload.get("reranked", False)),
            "chunks": chunks_out,
            "citations": citations_out,
            "duration_ms": round(ms, 2),
        },
        ensure_ascii=False,
    )

