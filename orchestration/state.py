"""Typed LangGraph workflow state and grounded citation/context serialization helpers."""

from __future__ import annotations

import re
from typing import Any, TypedDict

from retrieval.hybrid_retriever import (
    RetrievalResult,
    RetrievedColumn,
    RetrievedRelationship,
    RetrievedTable,
    SemanticHit,
)


class RAGState(TypedDict, total=False):
    """Serializable LangGraph state passed across retrieval, NL2SQL, guard, and answer nodes."""

    # Request / Session identity
    question: str
    thread_id: str
    session_id: str
    conversation_history: list[dict[str, str]]

    # Persona & tool-loaded skills (separate from RBAC bounds below)
    persona: str
    persona_name: str
    persona_description: str
    persona_domains: list[str]
    loaded_skills: list[str]
    loaded_skill_instructions: str
    active_persona_skills: list[str] | None
    unlocked_tools: list[str]
    skill_tool_owners: dict[str, str]
    skill_tool_calls: list[dict[str, Any]]
    agent_tool_calls: list[dict[str, Any]]
    agent_executed_sql: bool
    agent_has_pdf_evidence: bool
    agent_has_graph_evidence: bool
    pdf_chunks: list[dict[str, Any]]
    pdf_citations: list[dict[str, Any]]
    graph_evidence: list[dict[str, Any]]
    required_sources: list[str]
    source_status: dict[str, Any]
    # Effective RBAC data bounds for this turn (always freshly set; never inherited from checkpoints)
    authorized_allowed_tables: list[str] | None
    authorized_blocked_columns: list[str]

    # Retrieval context
    retrieved_context: str
    retrieved_tables: list[dict[str, Any]]
    relevant_relationships: list[dict[str, Any]]
    semantic_hits: list[dict[str, Any]]
    sufficient_context: bool

    # SQL generation & validation/execution
    answerable: bool
    generated_sql: str | None
    validated_sql: str | None
    sql_explanation: str | None
    sql_parameters: list[Any] | dict[str, Any]
    unanswerable_reason: str | None
    needs_more_schema: bool
    retrieval_retry_count: int
    validation_errors: list[str]
    retry_count: int
    last_step_status: str

    # Results, citations, answer & diagnostics
    query_results: dict[str, Any]
    answer: str
    citations: list[dict[str, Any]]
    timings: dict[str, float]
    error: str | None
    workflow_status: str


def build_initial_turn_state(
    *,
    question: str,
    thread_id: str,
    session_id: str,
    conversation_history: list[dict[str, str]] | None = None,
    persona: str = "overall_bi",
    persona_name: str = "Overall Business Intelligence",
    persona_description: str = "",
    persona_domains: list[str] | None = None,
    authorized_allowed_tables: list[str] | None = None,
    authorized_blocked_columns: list[str] | None = None,
    active_persona_skills: list[str] | None = None,
) -> RAGState:
    """Reset all per-turn fields explicitly so checkpointed state never leaks between turns."""
    return RAGState(
        question=question,
        thread_id=thread_id,
        session_id=session_id,
        conversation_history=list(conversation_history or []),
        persona=persona,
        persona_name=persona_name,
        persona_description=persona_description,
        persona_domains=list(persona_domains or []),
        loaded_skills=[],
        loaded_skill_instructions="",
        active_persona_skills=(
            list(active_persona_skills) if active_persona_skills is not None else None
        ),
        unlocked_tools=[],
        skill_tool_owners={},
        skill_tool_calls=[],
        agent_tool_calls=[],
        agent_executed_sql=False,
        agent_has_pdf_evidence=False,
        agent_has_graph_evidence=False,
        pdf_chunks=[],
        pdf_citations=[],
        graph_evidence=[],
        required_sources=[],
        source_status={},
        authorized_allowed_tables=(
            list(authorized_allowed_tables) if authorized_allowed_tables is not None else None
        ),
        authorized_blocked_columns=list(authorized_blocked_columns or []),
        retrieved_context="",
        retrieved_tables=[],
        relevant_relationships=[],
        semantic_hits=[],
        sufficient_context=False,
        answerable=False,
        generated_sql=None,
        validated_sql=None,
        sql_explanation=None,
        sql_parameters=[],
        unanswerable_reason=None,
        needs_more_schema=False,
        retrieval_retry_count=0,
        validation_errors=[],
        retry_count=0,
        last_step_status="",
        query_results={"columns": [], "rows": [], "row_count": 0, "truncated": False},
        answer="",
        citations=[],
        timings={},
        error=None,
        workflow_status="started",
    )


def reconstruction_retrieval_result(state: RAGState) -> RetrievalResult:
    """Reconstruct a RetrievalResult instance from JSON-serializable state dictionaries."""
    tables: list[RetrievedTable] = []
    for t in state.get("retrieved_tables", []):
        cols = [
            RetrievedColumn(
                column_name=str(c["column_name"]),
                data_type=str(c.get("data_type", "TEXT")),
                description=str(c.get("description", "")),
                is_primary_key=bool(c.get("is_primary_key", False)),
                is_foreign_key=bool(c.get("is_foreign_key", False)),
                not_null=bool(c.get("not_null", False)),
                default_value=str(c.get("default_value", "")),
                similarity_score=float(c.get("similarity_score", 0.0)),
                selection_reason=str(c.get("selection_reason", "")),
            )
            for c in t.get("columns", [])
        ]
        tables.append(
            RetrievedTable(
                table_name=str(t["table_name"]),
                description=str(t.get("description", "")),
                primary_keys=list(t.get("primary_keys", [])),
                score=float(t.get("score", 0.0)),
                selection_reason=str(t.get("selection_reason", "")),
                is_seed=bool(t.get("is_seed", False)),
                is_join_bridge=bool(t.get("is_join_bridge", False)),
                columns=cols,
            )
        )

    rels = [
        RetrievedRelationship(
            id=str(r["id"]),
            source_table=str(r["source_table"]),
            source_column=str(r["source_column"]),
            referenced_table=str(r["referenced_table"]),
            referenced_column=str(r["referenced_column"]),
            on_update=str(r.get("on_update", "NO ACTION")),
            on_delete=str(r.get("on_delete", "NO ACTION")),
            description=str(r.get("description", "")),
            selection_reason=str(r.get("selection_reason", "")),
        )
        for r in state.get("relevant_relationships", [])
    ]

    hits = [
        SemanticHit(
            doc_id=str(h["doc_id"]),
            document_type=str(h.get("document_type", "")),
            table_name=str(h["table_name"]),
            column_name=h.get("column_name"),
            similarity=float(h.get("similarity", 0.0)),
            description=str(h.get("description", "")),
        )
        for h in state.get("semantic_hits", [])
    ]

    return RetrievalResult(
        question=str(state.get("question", "")),
        tables=tables,
        relationships=rels,
        semantic_hits=hits,
        prompt_context=str(state.get("retrieved_context", "")),
    )


def build_sql_citations(
    *,
    sql: str | None,
    retrieved_tables: list[dict[str, Any]],
    relevant_relationships: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build deterministic schema citations strictly for tables/relationships used by the executed SQL."""
    if not sql:
        return []

    sql_lower = re.sub(r"'(?:''|[^'])*'", "''", sql).lower()
    used_tables: list[dict[str, Any]] = []
    used_table_names: set[str] = set()

    for tbl in retrieved_tables:
        name = str(tbl.get("table_name", ""))
        if not name:
            continue
        if re.search(rf"\b{re.escape(name.lower())}\b", sql_lower):
            used_tables.append(tbl)
            used_table_names.add(name.lower())

    citations: list[dict[str, Any]] = []
    idx = 1
    for tbl in used_tables:
        t_name = str(tbl["table_name"])
        used_cols = [
            str(c["column_name"])
            for c in tbl.get("columns", [])
            if re.search(rf"\b{re.escape(str(c['column_name']).lower())}\b", sql_lower)
        ]
        citations.append(
            {
                "index": idx,
                "citation_type": "table",
                "node_id": f"table:{t_name}",
                "table_name": t_name,
                "columns": used_cols,
                "description": str(tbl.get("description", "")),
            }
        )
        idx += 1

    for rel in relevant_relationships:
        src_t = str(rel.get("source_table", "")).lower()
        ref_t = str(rel.get("referenced_table", "")).lower()
        if src_t in used_table_names and ref_t in used_table_names:
            citations.append(
                {
                    "index": idx,
                    "citation_type": "relationship",
                    "relationship_id": str(rel.get("id", "")),
                    "source_table": rel.get("source_table"),
                    "source_column": rel.get("source_column"),
                    "referenced_table": rel.get("referenced_table"),
                    "referenced_column": rel.get("referenced_column"),
                    "description": str(rel.get("description", "")),
                }
            )
            idx += 1

    return citations

