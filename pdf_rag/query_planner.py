"""Hierarchical LLM query-planner agent ported verbatim from Intelligent-RAG/generation_service.py."""

from __future__ import annotations

import json
import logging
from typing import Any

from pydantic import BaseModel

from pdf_rag.gemini_client import (
    FALLBACK_MODEL,
    PRIMARY_MODEL,
    generate_content_with_fallback,
)

logger = logging.getLogger(__name__)


class DocumentTarget(BaseModel):
    document_id: str
    start_page: int | None = None
    end_page: int | None = None


class QueryPlan(BaseModel):
    rewritten_query: str
    sub_queries: list[str]
    top_k: int
    targets: list[DocumentTarget] = []


def _format_summary_catalog(document_summaries: list[dict[str, Any]]) -> str:
    """Format master and 10-page section cards concisely for query routing."""
    blocks: list[str] = []
    for doc in document_summaries:
        lines = [
            f"- document_id: {doc['document_id']} | filename: {doc['filename']}",
            f"  summary: {doc.get('master_summary', '')}",
        ]
        sections = doc.get("sections") or []
        if len(sections) > 1:
            for sec in sections:
                lines.append(f"  * pages {sec['start_page']}-{sec['end_page']}: {sec['summary']}")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


def plan_query(
    question: str,
    document_summaries: list[dict[str, Any]] | None = None,
    *,
    default_top_k: int = 5,
    gemini_api_key: str | None = None,
) -> QueryPlan:
    """Use Gemini structured JSON planning to rewrite queries, decompose sub-queries, and route targets."""
    if not gemini_api_key:
        return QueryPlan(
            rewritten_query=question,
            sub_queries=[question],
            top_k=max(1, int(default_top_k)),
            targets=[],
        )

    catalog_section = ""
    valid_ids: set[str] = set()
    if document_summaries:
        valid_ids = {str(d["document_id"]) for d in document_summaries if d.get("document_id")}
        catalog_section = (
            "\nAvailable documents and page-section summaries:\n"
            f"{_format_summary_catalog(document_summaries)}\n\n"
            "- targets: list of {document_id, start_page, end_page} selecting ONLY the relevant document(s) "
            "(and optional page ranges for large multi-section PDFs) needed to answer the question.\n"
            "  * Pick the specific matching document_id(s) when clear.\n"
            "  * For large PDFs with multiple sections, include start_page and end_page when specific sections clearly apply, or omit them (null) when the whole PDF is needed.\n"
            "  * Leave targets empty ([]) ONLY if the question is completely ambiguous across documents or clearly unrelated to all listed documents.\n"
        )

    prompt = (
        "You are a retrieval query-planner agent for a PDF RAG system.\n"
        "Analyze the user's question and return JSON with:\n"
        "- rewritten_query: a concise, keyword-rich search query with relevant synonyms.\n"
        "- sub_queries: focused search queries covering all parts of the question.\n"
        "- top_k: positive integer choosing how many chunks to retrieve based on the scope of the question "
        "(use fewer chunks like 3-5 for a single specific fact, more for multi-part comparisons, "
        "and as many as needed—such as 20, 30, or more—when the user asks for an exhaustive list or summary across an entire document).\n"
        f"{catalog_section}\n"
        f"Question: {question}"
    )

    try:
        from google.genai import types

        raw = generate_content_with_fallback(
            contents=prompt,
            models=(FALLBACK_MODEL, PRIMARY_MODEL),
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=QueryPlan,
            ),
            api_key=gemini_api_key,
        )
        data = json.loads(raw)
        rewritten = str(data.get("rewritten_query") or question).strip() or question
        sub_queries = [
            sq.strip()
            for sq in (data.get("sub_queries") or [])
            if isinstance(sq, str) and sq.strip()
        ]
        if not sub_queries:
            sub_queries = [rewritten]
        top_k = max(1, min(int(data.get("top_k", default_top_k)), 40))

        targets: list[DocumentTarget] = []
        for t in data.get("targets") or []:
            if not isinstance(t, dict):
                continue
            doc_id = str(t.get("document_id") or "")
            if doc_id not in valid_ids:
                continue
            sp = t.get("start_page")
            ep = t.get("end_page")
            if isinstance(sp, int) and isinstance(ep, int) and sp <= ep:
                targets.append(DocumentTarget(document_id=doc_id, start_page=sp, end_page=ep))
            else:
                targets.append(DocumentTarget(document_id=doc_id))

        return QueryPlan(
            rewritten_query=rewritten,
            sub_queries=sub_queries,
            top_k=top_k,
            targets=targets,
        )
    except Exception as exc:
        logger.warning("PDF query planner fell back to direct query (%s).", type(exc).__name__)
        return QueryPlan(
            rewritten_query=question,
            sub_queries=[question],
            top_k=max(1, int(default_top_k)),
            targets=[],
        )

