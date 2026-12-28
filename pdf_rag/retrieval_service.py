"""Hybrid PDF retrieval (Vector + BM25 + optional Cross-Encoder reranking) reused from Intelligent-RAG."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

from pdf_rag.reranker import PDFReranker
from pdf_rag.vector_store import PDFVectorStore

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for",
    "from", "how", "i", "in", "is", "it", "me", "of", "on", "or", "tell",
    "that", "the", "this", "to", "what", "when", "where", "which", "who",
    "why", "with", "you", "your", "about",
}


def _tokenize(text: str) -> list[str]:
    """Extract lowercase alphanumeric tokens, splitting camelCase and ignoring stopwords."""
    expanded = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    tokens = re.findall(r"[a-z0-9]+", expanded.lower())
    filtered = [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
    return filtered or tokens


def _compute_bm25_scores(query: str, documents: list[str]) -> list[float]:
    """Compute normalized BM25 keyword scores (with exact-phrase boost) across documents."""
    if not documents:
        return []

    query_tokens = _tokenize(query)
    if not query_tokens:
        return [0.0] * len(documents)

    doc_tokens_list = [_tokenize(doc) for doc in documents]
    num_docs = len(documents)
    avg_len = sum(len(dt) for dt in doc_tokens_list) / max(num_docs, 1)

    doc_freq: Counter[str] = Counter()
    for dt in doc_tokens_list:
        doc_freq.update(set(dt))

    k1 = 1.5
    b = 0.75
    normalized_query = " ".join(query_tokens)

    raw_scores: list[float] = []
    for dt in doc_tokens_list:
        if not dt:
            raw_scores.append(0.0)
            continue

        tf_map = Counter(dt)
        doc_len = len(dt)
        score = 0.0

        for term in set(query_tokens):
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            df = doc_freq[term]
            idf = math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)
            denom = tf + k1 * (1.0 - b + b * (doc_len / max(avg_len, 1.0)))
            score += idf * (tf * (k1 + 1.0)) / denom

        if len(query_tokens) >= 2 and normalized_query in " ".join(dt):
            score *= 1.35

        raw_scores.append(score)

    max_score = max(raw_scores, default=0.0)
    if max_score <= 0.0:
        return [0.0] * len(documents)

    return [s / max_score for s in raw_scores]


def _build_where_filter(
    *,
    document_id: str | None = None,
    document_ids: list[str] | None = None,
    targets: list[dict[str, Any]] | None = None,
    include_page_ranges: bool = True,
    filename: str | None = None,
    start_page: int | None = None,
    end_page: int | None = None,
) -> dict[str, Any] | None:
    """Build a ChromaDB metadata filter from explicit document filters or Intelligent-RAG routed targets."""
    clauses: list[dict[str, Any]] = []
    if document_id:
        clauses.append({"document_id": document_id})
    elif document_ids:
        unique_ids = list(dict.fromkeys(d.strip() for d in document_ids if d and d.strip()))
        if len(unique_ids) == 1:
            clauses.append({"document_id": unique_ids[0]})
        elif len(unique_ids) > 1:
            clauses.append({"$or": [{"document_id": d} for d in unique_ids]})
    elif targets:
        t_clauses: list[dict[str, Any]] = []
        seen_doc_only: set[str] = set()
        for target in targets:
            t_doc_id = target.get("document_id")
            if not t_doc_id:
                continue
            sp = target.get("start_page") if include_page_ranges else None
            ep = target.get("end_page") if include_page_ranges else None
            if isinstance(sp, int) and isinstance(ep, int):
                t_clauses.append(
                    {
                        "$and": [
                            {"document_id": t_doc_id},
                            {"page_number": {"$gte": sp}},
                            {"page_number": {"$lte": ep}},
                        ]
                    }
                )
            elif t_doc_id not in seen_doc_only:
                seen_doc_only.add(t_doc_id)
                t_clauses.append({"document_id": t_doc_id})
        if len(t_clauses) == 1:
            clauses.append(t_clauses[0])
        elif len(t_clauses) > 1:
            clauses.append({"$or": t_clauses})
    if filename:
        clauses.append({"filename": filename})
    if isinstance(start_page, int) and start_page >= 1:
        clauses.append({"page_number": {"$gte": start_page}})
    if isinstance(end_page, int) and end_page >= 1:
        clauses.append({"page_number": {"$lte": end_page}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


@dataclass(frozen=True)
class PDFRetrievalResult:
    """Structured result containing ranked PDF chunks and document/page-level citations."""

    query: str
    chunks: list[dict[str, Any]] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    reranked: bool = False


def build_pdf_citations(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert retrieved PDF chunks into deduplicated document+page citation records."""
    citations: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for chunk in chunks:
        meta = chunk.get("metadata") or {}
        doc_id = str(meta.get("document_id") or "")
        filename = str(meta.get("filename") or "document.pdf")
        page_num = int(meta.get("page_number") or 1)
        key = (doc_id or filename, page_num)
        if key in seen:
            continue
        seen.add(key)
        snippet = str(chunk.get("text") or "").strip()
        # Strip internal prefix tag for cleaner UI citation preview.
        if snippet.startswith("[Document:") and "\n" in snippet:
            snippet = snippet.split("\n", 1)[1].strip()
        citations.append(
            {
                "kind": "pdf",
                "document_id": doc_id,
                "filename": filename,
                "page_number": page_num,
                "extraction_method": str(meta.get("extraction_method") or "digital"),
                "score": round(float(chunk.get("hybrid_score") or chunk.get("cosine_similarity") or 0.0), 4),
                "excerpt": snippet[:280],
            }
        )
    return citations


def retrieve_chunks(
    *,
    query: str,
    vector_store: PDFVectorStore,
    reranker: PDFReranker | None = None,
    top_k: int = 5,
    document_id: str | None = None,
    document_ids: list[str] | None = None,
    filename: str | None = None,
    start_page: int | None = None,
    end_page: int | None = None,
    targets: list[dict[str, Any]] | None = None,
    search_queries: list[str] | None = None,
    progress_callback: Callable[[str, str, dict[str, Any]], None] | None = None,
) -> PDFRetrievalResult:
    """Two-stage hybrid retrieval (0.60 cosine + 0.40 BM25) with Intelligent-RAG hierarchical fallback."""
    effective_queries = [
        q.strip() for q in (search_queries or [query]) if q and q.strip()
    ] or [query]

    where_filter = _build_where_filter(
        document_id=document_id,
        document_ids=document_ids,
        targets=targets,
        include_page_ranges=True,
        filename=filename,
        start_page=start_page,
        end_page=end_page,
    )

    if progress_callback:
        progress_callback(
            "pdf.retrieval_started",
            "running",
            {"top_k": top_k, "filtered": bool(where_filter)},
        )

    def _run_search(active_filter: dict[str, Any] | None) -> tuple[list[dict[str, Any]], bool]:
        available_records = vector_store.matching_count(active_filter)
        if available_records == 0:
            return [], False

        candidate_limit = (
            available_records
            if available_records <= 1000
            else min(max(top_k * 8, 40), available_records)
        )
        merged_by_text: dict[str, dict[str, Any]] = {}

        for sq in effective_queries:
            q_vec = vector_store.embed_query(sq)
            raw = vector_store.query(
                query_embedding=q_vec,
                n_results=candidate_limit,
                where_filter=active_filter,
            )
            docs = (raw.get("documents") or [[]])[0]
            metas = (raw.get("metadatas") or [[]])[0]
            dists = (raw.get("distances") or [[]])[0]
            bm25_scores = _compute_bm25_scores(sq, docs)

            for doc, meta, dist, kw_score in zip(docs, metas, dists, bm25_scores):
                normalized = str(doc).strip()
                cosine_sim = 1.0 - float(dist)
                hybrid_score = (0.60 * max(0.0, cosine_sim)) + (0.40 * kw_score)
                existing = merged_by_text.get(normalized)
                if existing is None or hybrid_score > existing["hybrid_score"]:
                    merged_by_text[normalized] = {
                        "text": doc,
                        "metadata": dict(meta or {}),
                        "cosine_similarity": round(cosine_sim, 4),
                        "bm25_score": round(kw_score, 4),
                        "hybrid_score": round(hybrid_score, 4),
                    }

        candidates = sorted(
            merged_by_text.values(),
            key=lambda item: item["hybrid_score"],
            reverse=True,
        )
        rerank_limit = max(top_k * 3, 25)
        rerank_pool = candidates[:rerank_limit]

        did_rerank = False
        if reranker is not None and rerank_pool:
            if progress_callback:
                progress_callback(
                    "pdf.reranking_started",
                    "running",
                    {"candidates": len(rerank_pool)},
                )
            scores = reranker.rerank(query, [c["text"] for c in rerank_pool])
            if scores is not None and len(scores) == len(rerank_pool):
                did_rerank = True
                ranked = sorted(zip(scores, rerank_pool), key=lambda pair: pair[0], reverse=True)
                final_items: list[dict[str, Any]] = []
                for r_score, item in ranked[:top_k]:
                    final_items.append({**item, "rerank_score": round(float(r_score), 4)})
                if progress_callback:
                    progress_callback(
                        "pdf.reranking_completed",
                        "completed",
                        {"returned": len(final_items), "reranked": True},
                    )
                return final_items, True
            if progress_callback:
                progress_callback(
                    "pdf.reranking_completed",
                    "completed",
                    {"returned": min(len(rerank_pool), top_k), "reranked": False},
                )

        return rerank_pool[:top_k], did_rerank

    chunks, reranked = _run_search(where_filter)

    # Exact Intelligent-RAG hierarchical routing safeguards:
    # 1a. If routed page-range results are empty or weak (< 0.58), widen to full target document(s).
    if targets and not document_id and not document_ids:
        has_page_ranges = any(
            isinstance(t.get("start_page"), int) and isinstance(t.get("end_page"), int)
            for t in targets
        )
        best_sim = max((float(r.get("cosine_similarity") or 0.0) for r in chunks), default=0.0)
        if has_page_ranges and (not chunks or best_sim < 0.58):
            doc_only_filter = _build_where_filter(
                targets=targets,
                include_page_ranges=False,
                filename=filename,
            )
            wider_doc_chunks, wider_doc_reranked = _run_search(doc_only_filter)
            wider_best = max((float(r.get("cosine_similarity") or 0.0) for r in wider_doc_chunks), default=0.0)
            if wider_best > best_sim:
                chunks, reranked = wider_doc_chunks, wider_doc_reranked
                best_sim = wider_best

        # 1b. If routed document(s) missed a detail (< 0.55), fall back to global search across all PDFs.
        if not chunks or best_sim < 0.55:
            global_chunks, global_reranked = _run_search(None)
            global_best = max((float(r.get("cosine_similarity") or 0.0) for r in global_chunks), default=0.0)
            if global_best > best_sim:
                chunks, reranked = global_chunks, global_reranked
    elif not chunks and where_filter is not None and (start_page is not None or end_page is not None):
        doc_only_filter = _build_where_filter(
            document_id=document_id,
            document_ids=document_ids,
            filename=filename,
        )
        chunks, reranked = _run_search(doc_only_filter)

    citations = build_pdf_citations(chunks)
    if progress_callback:
        progress_callback(
            "pdf.retrieval_completed",
            "completed",
            {"hits": len(chunks), "citations": len(citations), "reranked": reranked},
        )
    return PDFRetrievalResult(query=query, chunks=chunks, citations=citations, reranked=reranked)

