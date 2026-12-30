"""Hierarchical PDF & 10-page section summary cards ported from Intelligent-RAG."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

from pdf_rag.gemini_client import (
    FALLBACK_MODEL,
    PRIMARY_MODEL,
    generate_content_with_fallback,
)

logger = logging.getLogger(__name__)

PAGES_PER_SECTION = 10
MAX_SECTION_EXCERPT_CHARS = 12_000
_STORE_LOCK = threading.Lock()


def _read_store(summaries_path: Path) -> dict[str, dict[str, Any]]:
    if not summaries_path.exists():
        return {}
    try:
        data = json.loads(summaries_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_store(summaries_path: Path, store: dict[str, dict[str, Any]]) -> None:
    summaries_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = summaries_path.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(store, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(summaries_path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def load_all_summaries(summaries_path: Path) -> list[dict[str, Any]]:
    """Return all stored document summary cards."""
    with _STORE_LOCK:
        return list(_read_store(summaries_path).values())


def get_document_summary(summaries_path: Path, document_id: str) -> dict[str, Any] | None:
    with _STORE_LOCK:
        return _read_store(summaries_path).get(document_id)


def delete_summary(summaries_path: Path, identifier: str) -> bool:
    """Remove a document summary matching document_id or filename."""
    with _STORE_LOCK:
        store = _read_store(summaries_path)
        to_delete = [
            doc_id
            for doc_id, entry in store.items()
            if doc_id == identifier or entry.get("filename") == identifier
        ]
        if not to_delete:
            return False
        for doc_id in to_delete:
            store.pop(doc_id, None)
        _write_store(summaries_path, store)
        return True


def _summarize_section(
    filename: str,
    start_page: int,
    end_page: int,
    combined_text: str,
    *,
    gemini_api_key: str | None = None,
) -> str:
    """Generate a concise 2-sentence summary card for a 10-page slice of a PDF."""
    excerpt = combined_text[:12000]
    if gemini_api_key:
        prompt = (
            f"Summarize pages {start_page} to {end_page} of '{filename}' in 2 concise sentences for search routing.\n"
            "Include the main subject/topics, key formulas/concepts, and any cover metadata "
            "(title, course code, author, ID, dates) if present.\n"
            "Return only the concise summary.\n\n"
            f"Content:\n{excerpt}"
        )
        try:
            summary = generate_content_with_fallback(
                contents=prompt,
                models=(FALLBACK_MODEL, PRIMARY_MODEL),
                api_key=gemini_api_key,
            )
            if summary:
                return summary
        except Exception as error:
            logger.warning(
                "Section summary failed for %s p%s-%s (%s); using excerpt fallback.",
                filename,
                start_page,
                end_page,
                type(error).__name__,
            )

    return excerpt[:300].replace("\n", " ").strip()


def _summarize_master(
    filename: str,
    sections: list[dict[str, Any]],
    *,
    gemini_api_key: str | None = None,
) -> str:
    """Combine section summaries into one Master PDF Summary Card."""
    if len(sections) == 1:
        return str(sections[0]["summary"])

    if gemini_api_key:
        section_lines = "\n".join(
            f"- Pages {s['start_page']}-{s['end_page']}: {s['summary']}"
            for s in sections
        )
        prompt = (
            f"Combine these section summaries for '{filename}' into one concise 3-4 sentence Master Summary Card.\n"
            "Preserve the main subject, cover metadata (course, author, ID, date if any), and all major topics across the document.\n"
            "Return only the summary.\n\n"
            f"{section_lines}"
        )
        try:
            summary = generate_content_with_fallback(
                contents=prompt,
                models=(FALLBACK_MODEL, PRIMARY_MODEL),
                api_key=gemini_api_key,
            )
            if summary:
                return summary
        except Exception as error:
            logger.warning(
                "Master summary failed for %s (%s); joining section summaries.",
                filename,
                type(error).__name__,
            )

    return " ".join(str(s["summary"]) for s in sections)[:600]


def generate_document_summaries(
    *,
    summaries_path: Path,
    extracted_pages: list[dict[str, Any]],
    filename: str,
    document_id: str,
    gemini_api_key: str | None = None,
) -> dict[str, Any]:
    """Build hierarchical 10-page section summaries and a Master PDF Summary Card."""
    sorted_pages = sorted(extracted_pages, key=lambda p: int(p["page_number"]))
    sections: list[dict[str, Any]] = []

    for idx in range(0, len(sorted_pages), PAGES_PER_SECTION):
        batch = sorted_pages[idx : idx + PAGES_PER_SECTION]
        start_page = int(batch[0]["page_number"])
        end_page = int(batch[-1]["page_number"])
        parts: list[str] = []
        used_chars = 0
        for p in batch:
            remaining = MAX_SECTION_EXCERPT_CHARS - used_chars
            if remaining <= 0:
                break
            chunk_str = f"[Page {p['page_number']}]\n{p['text']}"
            if len(chunk_str) > remaining:
                chunk_str = chunk_str[:remaining]
            parts.append(chunk_str)
            used_chars += len(chunk_str) + 2
        combined_text = "\n\n".join(parts)
        del parts
        section_summary = _summarize_section(
            filename,
            start_page,
            end_page,
            combined_text,
            gemini_api_key=gemini_api_key,
        )
        sections.append(
            {
                "start_page": start_page,
                "end_page": end_page,
                "summary": section_summary,
            }
        )

    master_summary = _summarize_master(filename, sections, gemini_api_key=gemini_api_key) if sections else ""
    entry: dict[str, Any] = {
        "document_id": document_id,
        "filename": filename,
        "master_summary": master_summary,
        "sections": sections,
    }

    with _STORE_LOCK:
        store = _read_store(summaries_path)
        store[document_id] = entry
        _write_store(summaries_path, store)
    return entry

