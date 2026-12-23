"""LangGraph StateGraph orchestrating Hybrid Retrieval -> LangChain NL2SQL -> Safe PG Execution -> Answer."""

from __future__ import annotations

import logging
import time
from typing import Any

from langgraph.graph import END, START, StateGraph

from nl2sql.answer_generator import GroqAnswerGenerator
from nl2sql.sql_generator import GroqSQLGenerator
from orchestration.state import (
    RAGState,
    build_sql_citations,
    reconstruction_retrieval_result,
)
from retrieval.hybrid_retriever import HybridRetriever
from semantic_gen.groq_client import GroqConfigError, GroqGenerationError
from sql_guard.executor import ReadOnlyPostgresExecutor
from sql_guard.validator import SQLValidationError, SQLValidator

logger = logging.getLogger(__name__)

MAX_SQL_REGENERATION_ATTEMPTS = 1
MAX_RETRIEVAL_EXPANSION_ATTEMPTS = 1


def _log_mem(stage: str, *, extra: str = "") -> None:
    """Lazy import avoids circular import when orchestration is imported before api package."""
    from api.memory_monitor import log_memory_stage

    log_memory_stage(stage, extra=extra)


class EcommerceRAGWorkflow:
    """Compiled LangGraph workflow with bounded validation retry and optional checkpointer."""

    def __init__(
        self,
        *,
        get_retriever: Any,
        get_sql_generator: Any,
        get_sql_validator: Any,
        get_sql_executor: Any,
        get_answer_generator: Any,
        get_skill_selector: Any | None = None,
        get_persona_registry: Any | None = None,
        retrieval_top_k: int = 8,
        retrieval_max_tables: int = 9,
        checkpointer: Any | None = None,
    ) -> None:
        self._get_retriever = get_retriever
        self._get_sql_generator = get_sql_generator
        self._get_sql_validator = get_sql_validator
        self._get_sql_executor = get_sql_executor
        self._get_answer_generator = get_answer_generator
        self._get_skill_selector = get_skill_selector
        self._get_persona_registry = get_persona_registry
        self._default_top_k = retrieval_top_k
        self._default_max_tables = retrieval_max_tables
        self._checkpointer = checkpointer
        self._compiled_graph = self._build_graph().compile(checkpointer=checkpointer)

    @property
    def checkpointer(self) -> Any | None:
        return self._checkpointer

    def _resolve_persona(self, state: RAGState) -> Any | None:
        if self._get_persona_registry is None:
            return None
        registry = self._get_persona_registry()
        if registry is None:
            return None
        return registry.get_persona(state.get("persona"))

    def _build_graph(self) -> StateGraph:
        builder = StateGraph(RAGState)
        builder.add_node("retrieve_context", self._node_retrieve_context)
        builder.add_node("select_skills", self._node_select_skills)
        builder.add_node("expand_retrieval", self._node_expand_retrieval)
        builder.add_node("generate_sql", self._node_generate_sql)
        builder.add_node("validate_and_execute", self._node_validate_and_execute)
        builder.add_node("handle_validation_error", self._node_handle_validation_error)
        builder.add_node("generate_answer", self._node_generate_answer)
        builder.add_node("handle_unanswerable", self._node_handle_unanswerable)

        builder.add_edge(START, "retrieve_context")
        builder.add_conditional_edges(
            "retrieve_context",
            self._route_after_retrieval,
            {
                "sufficient": "select_skills",
                "insufficient": "handle_unanswerable",
            },
        )
        builder.add_edge("select_skills", "generate_sql")
        builder.add_conditional_edges(
            "generate_sql",
            self._route_after_sql_generation,
            {
                "validate_and_execute": "validate_and_execute",
                "expand_retrieval": "expand_retrieval",
                "unanswerable": "handle_unanswerable",
            },
        )
        builder.add_conditional_edges(
            "expand_retrieval",
            self._route_after_expand_retrieval,
            {
                "retry_sql": "generate_sql",
                "unanswerable": "handle_unanswerable",
            },
        )
        builder.add_conditional_edges(
            "validate_and_execute",
            self._route_after_validate_and_execute,
            {
                "success": "generate_answer",
                "validation_error": "handle_validation_error",
                "execution_error": END,
            },
        )
        builder.add_conditional_edges(
            "handle_validation_error",
            self._route_after_validation_error,
            {
                "retry": "generate_sql",
                "abort": END,
            },
        )
        builder.add_edge("generate_answer", END)
        builder.add_edge("handle_unanswerable", END)
        return builder

    def _node_retrieve_context(self, state: RAGState) -> dict[str, Any]:
        t0 = time.monotonic()
        question = str(state["question"]).strip()
        history = state.get("conversation_history") or []
        retriever: HybridRetriever = self._get_retriever()

        top_k_val = int(state.get("timings", {}).get("top_k_override") or self._default_top_k)
        persona_cfg = self._resolve_persona(state)
        retrieve_kwargs: dict[str, Any] = {
            "top_k": top_k_val,
            "max_tables": self._default_max_tables,
        }
        if persona_cfg is not None:
            retrieve_kwargs["allowed_tables"] = persona_cfg.allowed_tables
            retrieve_kwargs["blocked_columns"] = persona_cfg.blocked_columns

        try:
            retrieval = retriever.retrieve(question=question, **retrieve_kwargs)
        except TypeError:
            retrieval = retriever.retrieve(
                question=question,
                top_k=top_k_val,
                max_tables=self._default_max_tables,
            )

        # Resolve context-dependent follow-ups when standalone semantic confidence is low.
        prev_user_q = next(
            (
                str(m.get("content", "")).strip()
                for m in reversed(history)
                if m.get("role") == "user" and str(m.get("content", "")).strip()
            ),
            "",
        )
        top_sim = max((h.similarity for h in retrieval.semantic_hits), default=0.0)
        if prev_user_q and top_sim < 0.35:
            combined_q = f"{prev_user_q} — {question}".strip()
            try:
                retrieval = retriever.retrieve(question=combined_q, **retrieve_kwargs)
            except TypeError:
                retrieval = retriever.retrieve(
                    question=combined_q,
                    top_k=top_k_val,
                    max_tables=self._default_max_tables,
                )

        r_dict = retrieval.to_dict()
        tables = r_dict["tables"]
        relationships = r_dict["relationships"]
        semantic_hits = r_dict["semantic_hits"]
        max_hit = max((float(h.get("similarity", 0.0)) for h in semantic_hits), default=0.0)
        # Keep context sufficient whenever tables were retrieved (NL2SQL decides true schema answerability).
        sufficient = len(tables) > 0 and (max_hit >= 0.05 or len(semantic_hits) == 0)

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        timings = dict(state.get("timings") or {})
        timings["retrieval_ms"] = round(elapsed_ms, 2)
        _log_mem(
            "workflow.retrieve_context",
            extra=f"tables={len(tables)}, rels={len(relationships)}",
        )

        return {
            "retrieved_context": retrieval.prompt_context,
            "retrieved_tables": tables,
            "relevant_relationships": relationships,
            "semantic_hits": [],  # Omit unused hit list to keep LangGraph checkpoints lean.
            "sufficient_context": sufficient,
            "timings": timings,
            "unanswerable_reason": (
                None
                if sufficient
                else (
                    f"Your current role ({persona_cfg.name}) does not have access to the data needed for this question."
                    if persona_cfg is not None
                    else "Insufficient schema context retrieved to answer this question."
                )
            ),
        }

    def _node_select_skills(self, state: RAGState) -> dict[str, Any]:
        persona_cfg = self._resolve_persona(state)
        selector = self._get_skill_selector() if self._get_skill_selector is not None else None
        if persona_cfg is None or selector is None:
            return {
                "loaded_skills": [],
                "loaded_skill_instructions": "",
                "skill_tool_calls": [],
            }

        t0 = time.monotonic()
        sel_res = selector.select_skills(
            persona=persona_cfg,
            question=str(state["question"]),
        )
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        timings = dict(state.get("timings") or {})
        timings["skill_select_ms"] = round(elapsed_ms, 2)
        _log_mem(
            "workflow.select_skills",
            extra=f"role={persona_cfg.id}, loaded={len(sel_res.loaded_skills)}, calls={len(sel_res.tool_calls)}",
        )
        return {
            "persona": persona_cfg.id,
            "persona_name": persona_cfg.name,
            "persona_description": persona_cfg.description,
            "loaded_skills": list(sel_res.loaded_skills),
            "loaded_skill_instructions": sel_res.loaded_instructions,
            "skill_tool_calls": list(sel_res.tool_calls),
            "timings": timings,
        }

    def _node_generate_sql(self, state: RAGState) -> dict[str, Any]:
        t0 = time.monotonic()
        sql_gen: GroqSQLGenerator = self._get_sql_generator()
        retrieval = reconstruction_retrieval_result(state)
        errors = state.get("validation_errors") or []
        feedback = errors[-1] if errors else None

        persona_cfg = self._resolve_persona(state)
        sql_kwargs: dict[str, Any] = {
            "question": str(state["question"]),
            "retrieval_result": retrieval,
            "conversation_history": state.get("conversation_history") or [],
            "validation_feedback": feedback,
        }
        if persona_cfg is not None:
            sql_kwargs["persona_name"] = persona_cfg.name
            sql_kwargs["persona_description"] = persona_cfg.description
            sql_kwargs["skill_instructions"] = state.get("loaded_skill_instructions") or ""

        try:
            res = sql_gen.generate_sql(**sql_kwargs)
        except TypeError:
            res = sql_gen.generate_sql(
                question=str(state["question"]),
                retrieval_result=retrieval,
                conversation_history=state.get("conversation_history") or [],
                validation_feedback=feedback,
            )

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        timings = dict(state.get("timings") or {})
        timings["sql_gen_ms"] = round(timings.get("sql_gen_ms", 0.0) + elapsed_ms, 2)
        _log_mem("workflow.generate_sql", extra=f"answerable={res.answerable}")

        return {
            "answerable": res.answerable,
            "generated_sql": res.sql,
            "sql_explanation": res.explanation,
            "sql_parameters": res.parameters,
            "unanswerable_reason": res.unanswerable_reason,
            "needs_more_schema": bool(getattr(res, "needs_more_schema", False)),
            "timings": timings,
        }

    def _node_expand_retrieval(self, state: RAGState) -> dict[str, Any]:
        t0 = time.monotonic()
        retries = int(state.get("retrieval_retry_count") or 0) + 1
        question = str(state["question"]).strip()
        missing_hint = str(state.get("unanswerable_reason") or "").strip()
        expanded_query = f"{question} — {missing_hint}".strip() if missing_hint else question

        existing_tables = list(state.get("retrieved_tables") or [])
        existing_names = {str(t.get("table_name", "")) for t in existing_tables}
        existing_rels = list(state.get("relevant_relationships") or [])

        top_k_val = int(state.get("timings", {}).get("top_k_override") or self._default_top_k)
        wider_top_k = max(top_k_val * 2, 16)
        wider_max_tables = max(self._default_max_tables * 2, len(existing_tables) + 4)

        persona_cfg = self._resolve_persona(state)
        expand_kwargs: dict[str, Any] = {
            "question": expanded_query,
            "top_k": wider_top_k,
            "max_tables": wider_max_tables,
        }
        if persona_cfg is not None:
            expand_kwargs["allowed_tables"] = persona_cfg.allowed_tables
            expand_kwargs["blocked_columns"] = persona_cfg.blocked_columns

        retriever: HybridRetriever = self._get_retriever()
        try:
            retrieval = retriever.retrieve(**expand_kwargs)
        except TypeError:
            retrieval = retriever.retrieve(
                question=expanded_query,
                top_k=wider_top_k,
                max_tables=wider_max_tables,
            )
        r_dict = retrieval.to_dict()
        new_tables = r_dict["tables"]
        new_names = {str(t.get("table_name", "")) for t in new_tables}
        found_new = bool(new_names - existing_names)

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        timings = dict(state.get("timings") or {})
        timings["retrieval_ms"] = round(timings.get("retrieval_ms", 0.0) + elapsed_ms, 2)
        _log_mem(
            "workflow.expand_retrieval",
            extra=f"attempt={retries}, found_new={found_new}, tables={len(new_tables)}",
        )

        if not found_new:
            return {
                "retrieval_retry_count": retries,
                "needs_more_schema": False,
                "retrieved_tables": existing_tables,
                "relevant_relationships": existing_rels,
                "last_step_status": "no_new_schema",
                "timings": timings,
            }

        return {
            "retrieval_retry_count": retries,
            "needs_more_schema": False,
            "retrieved_context": retrieval.prompt_context,
            "retrieved_tables": new_tables,
            "relevant_relationships": r_dict["relationships"],
            "semantic_hits": [],
            "last_step_status": "expanded_schema",
            "timings": timings,
        }

    def _node_validate_and_execute(self, state: RAGState) -> dict[str, Any]:
        raw_sql = state.get("generated_sql") or ""
        params = state.get("sql_parameters")
        validator: SQLValidator = self._get_sql_validator()
        executor: ReadOnlyPostgresExecutor = self._get_sql_executor()

        persona_cfg = self._resolve_persona(state)
        try:
            try:
                if persona_cfg is not None:
                    validated = validator.validate(
                        sql=raw_sql,
                        parameters=params,
                        allowed_tables=persona_cfg.allowed_tables,
                        blocked_columns=persona_cfg.blocked_columns,
                        role_name=persona_cfg.name,
                    )
                else:
                    validated = validator.validate(sql=raw_sql, parameters=params)
            except TypeError:
                validated = validator.validate(sql=raw_sql, parameters=params)
        except SQLValidationError as exc:
            logger.warning("Generated SQL failed validation: %s", exc)
            errors = list(state.get("validation_errors") or [])
            errors.append(str(exc))
            return {
                "validation_errors": errors,
                "last_step_status": "validation_error",
                "error": f"SQL validation failed: {exc}",
            }

        exec_result = executor.execute(validated)
        timings = dict(state.get("timings") or {})
        timings["sql_exec_ms"] = round(exec_result.duration_ms, 2)
        _log_mem(
            "workflow.validate_and_execute",
            extra=f"success={exec_result.success}, rows={exec_result.row_count}",
        )

        if not exec_result.success:
            return {
                "validated_sql": validated.validated_sql,
                "last_step_status": "execution_error",
                "query_results": {"columns": [], "rows": [], "row_count": 0, "truncated": False},
                "answer": f"The database query could not be completed: {exec_result.error}",
                "citations": [],
                "error": exec_result.error,
                "timings": timings,
                "workflow_status": "execution_error",
            }

        return {
            "validated_sql": validated.validated_sql,
            "last_step_status": "success",
            "query_results": {
                "columns": exec_result.columns,
                "rows": exec_result.rows,
                "row_count": exec_result.row_count,
                "truncated": exec_result.truncated,
            },
            "error": None,
            "timings": timings,
        }

    def _node_handle_validation_error(self, state: RAGState) -> dict[str, Any]:
        retries = int(state.get("retry_count") or 0) + 1
        errors = list(state.get("validation_errors") or [])
        latest_err = errors[-1] if errors else "Validation failed."

        if retries <= MAX_SQL_REGENERATION_ATTEMPTS:
            logger.info("Retrying SQL generation (%d/%d) after validation error.", retries, MAX_SQL_REGENERATION_ATTEMPTS)
            return {
                "retry_count": retries,
                "workflow_status": "retrying_sql",
            }

        return {
            "retry_count": retries,
            "query_results": {"columns": [], "rows": [], "row_count": 0, "truncated": False},
            "answer": (
                "I generated a SQL query for your question, but it did not pass safety and "
                f"schema validation: {latest_err}"
            ),
            "citations": [],
            "error": f"SQL validation failed: {latest_err}",
            "workflow_status": "validation_error",
        }

    def _node_generate_answer(self, state: RAGState) -> dict[str, Any]:
        t0 = time.monotonic()
        sql_str = state.get("validated_sql") or state.get("generated_sql") or ""
        q_results = state.get("query_results") or {}
        columns = list(q_results.get("columns") or [])
        rows = list(q_results.get("rows") or [])
        row_count = int(q_results.get("row_count") or 0)
        truncated = bool(q_results.get("truncated") or False)

        persona_cfg = self._resolve_persona(state)
        answer_gen: GroqAnswerGenerator = self._get_answer_generator()
        ans_kwargs: dict[str, Any] = {
            "question": str(state["question"]),
            "sql": sql_str,
            "sql_explanation": str(state.get("sql_explanation") or ""),
            "columns": columns,
            "rows": rows,
            "row_count": row_count,
            "truncated": truncated,
            "conversation_history": state.get("conversation_history") or [],
        }
        if persona_cfg is not None:
            ans_kwargs["persona_name"] = persona_cfg.name
            ans_kwargs["persona_description"] = persona_cfg.description
            ans_kwargs["skill_instructions"] = state.get("loaded_skill_instructions") or ""

        try:
            try:
                res = answer_gen.generate_answer(**ans_kwargs)
            except TypeError:
                res = answer_gen.generate_answer(
                    question=str(state["question"]),
                    sql=sql_str,
                    sql_explanation=str(state.get("sql_explanation") or ""),
                    columns=columns,
                    rows=rows,
                    row_count=row_count,
                    truncated=truncated,
                    conversation_history=state.get("conversation_history") or [],
                )
            answer_text = res.answer
        except (GroqConfigError, GroqGenerationError) as exc:
            logger.warning("Answer synthesis fallback due to Groq error: %s", exc)
            if row_count == 0:
                answer_text = "The query ran successfully and returned 0 matching records."
            else:
                answer_text = (
                    f"The query returned {row_count} row(s). "
                    "See the Query Results section below for the full data."
                )

        citations = build_sql_citations(
            sql=sql_str,
            retrieved_tables=state.get("retrieved_tables") or [],
            relevant_relationships=state.get("relevant_relationships") or [],
        )

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        timings = dict(state.get("timings") or {})
        timings["answer_ms"] = round(elapsed_ms, 2)
        _log_mem("workflow.generate_answer", extra=f"citations={len(citations)}")

        return {
            "answer": answer_text,
            "citations": citations,
            "timings": timings,
            "error": None,
            "workflow_status": "completed",
        }

    def _node_handle_unanswerable(self, state: RAGState) -> dict[str, Any]:
        reason = (
            state.get("unanswerable_reason")
            or state.get("sql_explanation")
            or "This question cannot be answered from the available e-commerce database schema."
        )
        return {
            "answerable": False,
            "generated_sql": None,
            "validated_sql": None,
            "answer": str(reason),
            "citations": [],
            "query_results": {"columns": [], "rows": [], "row_count": 0, "truncated": False},
            "error": None,
            "workflow_status": "unanswerable",
        }

    @staticmethod
    def _route_after_retrieval(state: RAGState) -> str:
        return "sufficient" if state.get("sufficient_context") else "insufficient"

    @staticmethod
    def _route_after_sql_generation(state: RAGState) -> str:
        if state.get("answerable") and state.get("generated_sql"):
            return "validate_and_execute"
        if (
            state.get("needs_more_schema")
            and int(state.get("retrieval_retry_count") or 0) < MAX_RETRIEVAL_EXPANSION_ATTEMPTS
        ):
            return "expand_retrieval"
        return "unanswerable"

    @staticmethod
    def _route_after_expand_retrieval(state: RAGState) -> str:
        return "retry_sql" if state.get("last_step_status") == "expanded_schema" else "unanswerable"

    @staticmethod
    def _route_after_validate_and_execute(state: RAGState) -> str:
        status = state.get("last_step_status")
        if status == "success":
            return "success"
        if status == "validation_error":
            return "validation_error"
        return "execution_error"

    @staticmethod
    def _route_after_validation_error(state: RAGState) -> str:
        if int(state.get("retry_count") or 0) <= MAX_SQL_REGENERATION_ATTEMPTS:
            return "retry"
        return "abort"

    def run(
        self,
        initial_state: RAGState,
        *,
        thread_id: str,
        top_k: int | None = None,
    ) -> RAGState:
        """Invoke the compiled workflow using LangGraph thread_id checkpoint config."""
        if top_k is not None:
            timings = dict(initial_state.get("timings") or {})
            timings["top_k_override"] = float(top_k)
            initial_state["timings"] = timings

        config = {"configurable": {"thread_id": str(thread_id)}}
        return self._compiled_graph.invoke(initial_state, config=config)

