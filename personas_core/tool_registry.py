"""Centralized LLM-callable business tool registry binding existing project functions directly."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from api.events import emit_active_event
from orchestration.state import build_sql_citations
from retrieval.hybrid_retriever import HybridRetriever, RetrievalError, RetrievalResult
from sql_guard.executor import ReadOnlyPostgresExecutor
from sql_guard.validator import SQLValidationError, SQLValidator

# Centralized allowlist of real existing business-operation tools declared by skills/*.yaml.
# Each name binds directly to an existing project method (zero duplicate business implementations).
AVAILABLE_BUSINESS_TOOLS: frozenset[str] = frozenset(
    {
        "retrieve_schema_context",
        "search_similar_tables",
        "search_similar_columns",
        "run_validated_sql_query",
        "build_sql_citations",
    }
)


class RetrieveSchemaInput(BaseModel):
    """Arguments for HybridRetriever.retrieve."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(..., min_length=2, max_length=500, description="Business question or schema concept to retrieve.")
    top_k: int = Field(default=8, ge=1, le=20, description="Maximum vector similarity hits to fetch.")
    max_tables: int = Field(default=9, ge=1, le=15, description="Maximum tables to include after graph expansion.")


class VectorSearchInput(BaseModel):
    """Arguments for Neo4jVectorStore.query_similar_tables / query_similar_columns."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(..., min_length=2, max_length=400, description="Natural-language concept to search in Neo4j vector index.")
    top_k: int = Field(default=5, ge=1, le=15, description="Maximum matches to return.")


class RunValidatedSQLInput(BaseModel):
    """Arguments for SQLValidator.validate -> ReadOnlyPostgresExecutor.execute."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    sql: str = Field(
        ...,
        min_length=6,
        max_length=4000,
        description="Single read-only PostgreSQL SELECT or WITH...SELECT query using only authorized schema tables/columns.",
    )
    explanation: str = Field(
        default="Query executed to gather evidence.",
        min_length=1,
        max_length=500,
        description="Short plain-English explanation of what this SQL computes.",
    )


class BuildCitationsInput(BaseModel):
    """Arguments for orchestration.state.build_sql_citations."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    sql: str = Field(default="", max_length=4000, description="Executed SQL query (defaults to latest executed query).")


@dataclass
class ToolExecutionContext:
    """Per-turn isolated state collector for tools invoked by the LLM during a single turn."""

    allowed_tables: frozenset[str] | None
    blocked_columns: frozenset[str]
    role_name: str
    skill_tool_owners: dict[str, str] = field(default_factory=dict)
    retrieved_result: RetrievalResult | None = None
    last_sql: str | None = None
    last_sql_explanation: str | None = None
    last_query_results: dict[str, Any] = field(
        default_factory=lambda: {"columns": [], "rows": [], "row_count": 0, "truncated": False}
    )
    last_citations: list[dict[str, Any]] = field(default_factory=list)
    executed_queries: list[dict[str, Any]] = field(default_factory=list)
    last_validation_error: str | None = None
    sql_exec_ms: float = 0.0
    retrieval_ms: float = 0.0
    tool_calls_log: list[dict[str, Any]] = field(default_factory=list)
    _seen_signatures: set[str] = field(default_factory=set)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def mark_or_check_duplicate(self, tool_name: str, args: dict[str, Any]) -> bool:
        sig = f"{tool_name}:{json.dumps(args, sort_keys=True, default=str)}"
        with self._lock:
            if sig in self._seen_signatures:
                return True
            self._seen_signatures.add(sig)
            return False


def _merge_retrieval_results(
    base: RetrievalResult | None,
    incoming: RetrievalResult,
) -> RetrievalResult:
    """Merge newly retrieved schema tables/relationships without duplicating entries."""
    if base is None:
        return incoming
    tbl_map = {t.table_name: t for t in base.tables}
    for t in incoming.tables:
        if t.table_name not in tbl_map:
            tbl_map[t.table_name] = t
    rel_map = {r.id: r for r in base.relationships}
    for r in incoming.relationships:
        if r.id not in rel_map:
            rel_map[r.id] = r
    merged_tables = list(tbl_map.values())
    merged_rels = list(rel_map.values())
    # Rebuild prompt context directly via existing helper inside hybrid_retriever
    from retrieval.hybrid_retriever import _format_prompt_context

    return RetrievalResult(
        question=incoming.question,
        tables=merged_tables,
        relationships=merged_rels,
        semantic_hits=base.semantic_hits + incoming.semantic_hits,
        prompt_context=_format_prompt_context(merged_tables, merged_rels),
    )


def build_skill_business_tools(
    *,
    unlocked_tool_names: list[str],
    context: ToolExecutionContext,
    retriever: HybridRetriever,
    sql_validator: SQLValidator,
    sql_executor: ReadOnlyPostgresExecutor,
) -> tuple[list[StructuredTool], dict[str, StructuredTool]]:
    """Create LangChain StructuredTools wrapping EXISTING project functions for unlocked skills only."""
    allowed_names = [
        name for name in dict.fromkeys(unlocked_tool_names) if name in AVAILABLE_BUSINESS_TOOLS
    ]
    tools: list[StructuredTool] = []
    tool_map: dict[str, StructuredTool] = {}

    def _emit_tool(event_type: str, tool_name: str, status: str, data: dict[str, Any]) -> None:
        payload = {
            "tool": tool_name,
            "skill": context.skill_tool_owners.get(tool_name, ""),
            **data,
        }
        emit_active_event(event_type, stage="tool", status=status, data=payload)

    def _run_retrieve_schema(query: str, top_k: int = 8, max_tables: int = 9) -> str:
        t0 = time.monotonic()
        _emit_tool("tool.started", "retrieve_schema_context", "running", {"purpose": "Hybrid Neo4j vector + graph schema retrieval", "args": {"query": query[:120], "top_k": top_k, "max_tables": max_tables}})
        emit_active_event("retrieval.started", stage="retrieval", status="running", data={"source": "neo4j_hybrid"})
        try:
            res = retriever.retrieve(
                question=query,
                top_k=top_k,
                max_tables=max_tables,
                allowed_tables=context.allowed_tables,
                blocked_columns=context.blocked_columns,
            )
            ms = round((time.monotonic() - t0) * 1000.0, 2)
            context.retrieval_ms = round(context.retrieval_ms + ms, 2)
            context.retrieved_result = _merge_retrieval_results(context.retrieved_result, res)
            table_names = [t.table_name for t in res.tables]
            emit_active_event(
                "retrieval.completed",
                stage="retrieval",
                status="completed",
                data={"tables": len(table_names), "relationships": len(res.relationships), "duration_ms": ms},
            )
            _emit_tool(
                "tool.completed",
                "retrieve_schema_context",
                "completed",
                {"duration_ms": ms, "summary": f"Retrieved {len(table_names)} table(s) and {len(res.relationships)} FK link(s)."},
            )
            return json.dumps(
                {
                    "tables": table_names,
                    "relationship_count": len(res.relationships),
                    "schema_context": res.prompt_context[:4500],
                },
                ensure_ascii=False,
            )
        except (RetrievalError, Exception) as exc:
            ms = round((time.monotonic() - t0) * 1000.0, 2)
            _emit_tool("tool.failed", "retrieve_schema_context", "failed", {"duration_ms": ms, "error": type(exc).__name__})
            return json.dumps({"error": f"Schema retrieval failed: {type(exc).__name__}"})

    def _run_search_tables(query: str, top_k: int = 5) -> str:
        t0 = time.monotonic()
        _emit_tool("tool.started", "search_similar_tables", "running", {"purpose": "Neo4j vector search for matching tables", "args": {"query": query[:120], "top_k": top_k}})
        emit_active_event("vector_retrieval.started", stage="retrieval", status="running", data={"target": "tables"})
        try:
            embedder = retriever._get_embedder()
            vs = retriever._get_vector_store()
            vec = embedder.embed_texts([query])[0]
            rows = vs.query_similar_tables(vec, top_k=max(top_k, len(context.allowed_tables or ()) or top_k))
            allowed_l = {t.lower() for t in context.allowed_tables} if context.allowed_tables is not None else None
            filtered = [
                {
                    "table_name": str(r.get("table_name") or ""),
                    "similarity": round(float(r.get("similarity") or 0.0), 4),
                    "description": str(r.get("description") or "")[:180],
                }
                for r in rows
                if allowed_l is None or str(r.get("table_name") or "").lower() in allowed_l
            ][:top_k]
            ms = round((time.monotonic() - t0) * 1000.0, 2)
            emit_active_event("vector_retrieval.completed", stage="retrieval", status="completed", data={"target": "tables", "hits": len(filtered), "duration_ms": ms})
            _emit_tool("tool.completed", "search_similar_tables", "completed", {"duration_ms": ms, "summary": f"Found {len(filtered)} authorized table match(es)."})
            return json.dumps({"tables": filtered}, ensure_ascii=False)
        except Exception as exc:
            ms = round((time.monotonic() - t0) * 1000.0, 2)
            _emit_tool("tool.failed", "search_similar_tables", "failed", {"duration_ms": ms, "error": type(exc).__name__})
            return json.dumps({"error": f"Table vector search failed: {type(exc).__name__}"})

    def _run_search_columns(query: str, top_k: int = 5) -> str:
        t0 = time.monotonic()
        _emit_tool("tool.started", "search_similar_columns", "running", {"purpose": "Neo4j vector search for matching columns", "args": {"query": query[:120], "top_k": top_k}})
        emit_active_event("vector_retrieval.started", stage="retrieval", status="running", data={"target": "columns"})
        try:
            embedder = retriever._get_embedder()
            vs = retriever._get_vector_store()
            vec = embedder.embed_texts([query])[0]
            rows = vs.query_similar_columns(vec, top_k=max(top_k * 2, 10))
            allowed_l = {t.lower() for t in context.allowed_tables} if context.allowed_tables is not None else None
            blocked_l = {c.lower() for c in context.blocked_columns}
            filtered: list[dict[str, Any]] = []
            for r in rows:
                t_name = str(r.get("table_name") or "")
                c_name = str(r.get("column_name") or "")
                if allowed_l is not None and t_name.lower() not in allowed_l:
                    continue
                if f"{t_name.lower()}.{c_name.lower()}" in blocked_l:
                    continue
                filtered.append(
                    {
                        "table_name": t_name,
                        "column_name": c_name,
                        "similarity": round(float(r.get("similarity") or 0.0), 4),
                        "description": str(r.get("description") or "")[:160],
                    }
                )
                if len(filtered) >= top_k:
                    break
            ms = round((time.monotonic() - t0) * 1000.0, 2)
            emit_active_event("vector_retrieval.completed", stage="retrieval", status="completed", data={"target": "columns", "hits": len(filtered), "duration_ms": ms})
            _emit_tool("tool.completed", "search_similar_columns", "completed", {"duration_ms": ms, "summary": f"Found {len(filtered)} authorized column match(es)."})
            return json.dumps({"columns": filtered}, ensure_ascii=False)
        except Exception as exc:
            ms = round((time.monotonic() - t0) * 1000.0, 2)
            _emit_tool("tool.failed", "search_similar_columns", "failed", {"duration_ms": ms, "error": type(exc).__name__})
            return json.dumps({"error": f"Column vector search failed: {type(exc).__name__}"})

    def _run_validated_sql(sql: str, explanation: str = "Query executed to gather evidence.") -> str:
        t0 = time.monotonic()
        _emit_tool(
            "tool.started",
            "run_validated_sql_query",
            "running",
            {"purpose": "Validate and execute read-only PostgreSQL query", "args": {"explanation": explanation[:160]}},
        )
        emit_active_event("sql_validation.started", stage="database", status="running", data={})
        try:
            validated = sql_validator.validate(
                sql=sql,
                allowed_tables=context.allowed_tables,
                blocked_columns=context.blocked_columns,
                role_name=context.role_name,
            )
            emit_active_event(
                "sql_validation.completed",
                stage="database",
                status="completed",
                data={"tables": len(validated.referenced_tables)},
            )
        except SQLValidationError as exc:
            ms = round((time.monotonic() - t0) * 1000.0, 2)
            context.last_validation_error = str(exc)
            emit_active_event(
                "sql_validation.completed",
                stage="database",
                status="failed",
                data={"reason": str(exc)[:180]},
            )
            _emit_tool("tool.failed", "run_validated_sql_query", "failed", {"duration_ms": ms, "error": "SQLValidationError"})
            return json.dumps({"status": "validation_error", "error": str(exc)})

        emit_active_event("sql_execution.started", stage="database", status="running", data={})
        exec_res = sql_executor.execute(validated)
        ms = round((time.monotonic() - t0) * 1000.0, 2)
        context.sql_exec_ms = round(context.sql_exec_ms + exec_res.duration_ms, 2)
        if not exec_res.success:
            emit_active_event(
                "sql_execution.completed",
                stage="database",
                status="failed",
                data={"duration_ms": round(exec_res.duration_ms, 2)},
            )
            _emit_tool("tool.failed", "run_validated_sql_query", "failed", {"duration_ms": ms, "error": "ExecutionError"})
            return json.dumps({"status": "execution_error", "error": str(exec_res.error)})

        context.last_sql = validated.validated_sql
        context.last_sql_explanation = explanation
        context.last_validation_error = None
        # Clear any citations generated for an earlier SQL call so final answer stays grounded.
        context.last_citations = []
        context.last_query_results = {
            "columns": exec_res.columns,
            "rows": exec_res.rows,
            "row_count": exec_res.row_count,
            "truncated": exec_res.truncated,
        }
        # Retain bounded history of executed queries so multi-query agent turns don't drop earlier evidence.
        if len(context.executed_queries) < 5:
            context.executed_queries.append(
                {
                    "explanation": explanation[:200],
                    "sql": validated.validated_sql[:600],
                    "row_count": exec_res.row_count,
                    "columns": exec_res.columns[:12],
                    "rows_preview": exec_res.rows[:10],
                }
            )
        emit_active_event(
            "sql_execution.completed",
            stage="database",
            status="completed",
            data={"row_count": exec_res.row_count, "duration_ms": round(exec_res.duration_ms, 2)},
        )
        _emit_tool(
            "tool.completed",
            "run_validated_sql_query",
            "completed",
            {"duration_ms": ms, "summary": f"Returned {exec_res.row_count} row(s) across {len(exec_res.columns)} column(s)."},
        )
        return json.dumps(
            {
                "status": "ok",
                "columns": exec_res.columns,
                "row_count": exec_res.row_count,
                "truncated": exec_res.truncated,
                "rows_preview": exec_res.rows[:25],
            },
            default=str,
            ensure_ascii=False,
        )

    def _run_build_citations(sql: str = "") -> str:
        t0 = time.monotonic()
        target_sql = (sql or "").strip() or (context.last_sql or "")
        if not target_sql:
            return json.dumps({"citation_count": 0, "citations": []}, ensure_ascii=False)
        r_dict = context.retrieved_result.to_dict() if context.retrieved_result else {"tables": [], "relationships": []}
        _emit_tool("tool.started", "build_sql_citations", "running", {"purpose": "Extract grounded table/FK citations from executed SQL", "args": {}})
        cites = build_sql_citations(
            sql=target_sql,
            retrieved_tables=r_dict.get("tables", []),
            relevant_relationships=r_dict.get("relationships", []),
        )
        # Only cache citations when they correspond to the actual executed SQL query.
        if context.last_sql and target_sql == context.last_sql:
            context.last_citations = cites
        ms = round((time.monotonic() - t0) * 1000.0, 2)
        _emit_tool("tool.completed", "build_sql_citations", "completed", {"duration_ms": ms, "summary": f"Prepared {len(cites)} grounded citation(s)."})
        return json.dumps({"citation_count": len(cites), "citations": cites}, ensure_ascii=False)

    builders: dict[str, tuple[Any, type[BaseModel], str]] = {
        "retrieve_schema_context": (
            _run_retrieve_schema,
            RetrieveSchemaInput,
            "Run hybrid Neo4j vector + foreign-key graph traversal to retrieve authorized schema tables and join paths.",
        ),
        "search_similar_tables": (
            _run_search_tables,
            VectorSearchInput,
            "Search Neo4j Table vector index for the most relevant authorized database tables.",
        ),
        "search_similar_columns": (
            _run_search_columns,
            VectorSearchInput,
            "Search Neo4j Column vector index for relevant authorized database columns.",
        ),
        "run_validated_sql_query": (
            _run_validated_sql,
            RunValidatedSQLInput,
            "Validate (SQLGlot AST + RBAC + EXPLAIN) and execute a single read-only PostgreSQL SELECT query.",
        ),
        "build_sql_citations": (
            _run_build_citations,
            BuildCitationsInput,
            "Generate grounded table and Neo4j foreign-key citations for the executed SQL query.",
        ),
    }

    for name in allowed_names:
        fn, schema_cls, desc = builders[name]
        st = StructuredTool.from_function(
            func=fn,
            name=name,
            description=desc,
            args_schema=schema_cls,
        )
        tools.append(st)
        tool_map[name] = st

    return tools, tool_map

