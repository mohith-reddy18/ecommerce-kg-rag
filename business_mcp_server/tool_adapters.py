"""Thin adapters delegating strictly to the unmodified existing build_skill_business_tools(...).

Never duplicates SQL queries or business logic. Enforces the fixed five-tool allowlist,
strict server-side table/column restrictions, input validation, and sanitized JSON responses.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from business_mcp_server.config import APPROVED_BUSINESS_MCP_TOOLS, BusinessMCPServerSettings
from business_mcp_server.logging_utils import log_event
from personas_core.tool_registry import ToolExecutionContext, build_skill_business_tools
from sql_guard.executor import ReadOnlyPostgresExecutor
from sql_guard.validator import SQLValidator

logger = logging.getLogger("business_mcp_server")

_ALLOWED_SORT_BY: frozenset[str] = frozenset({"revenue", "units_sold", "avg_rating"})


def _sanitize_error_response(tool_name: str, error_code: str, message: str, duration_ms: float) -> str:
    return json.dumps(
        {
            "status": "error",
            "tool": tool_name,
            "error_code": error_code,
            "error": message,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "truncated": False,
            "duration_ms": round(duration_ms, 2),
        },
        ensure_ascii=False,
    )


def invoke_existing_business_tool(
    *,
    tool_name: str,
    arguments: dict[str, Any],
    settings: BusinessMCPServerSettings,
    sql_validator: SQLValidator,
    sql_executor: ReadOnlyPostgresExecutor,
) -> str:
    """Invoke one of the five approved existing business tools through build_skill_business_tools."""
    t0 = time.monotonic()

    if tool_name not in APPROVED_BUSINESS_MCP_TOOLS:
        return _sanitize_error_response(
            tool_name, "tool_not_allowed", "Requested tool is not exposed by this server.", 0.0
        )

    cleaned_args = dict(arguments)
    if tool_name == "analyze_product_performance":
        raw_sort = str(cleaned_args.get("sort_by", "revenue")).strip().lower()
        if raw_sort not in _ALLOWED_SORT_BY:
            return _sanitize_error_response(
                tool_name,
                "invalid_arguments",
                "sort_by must be one of: 'revenue', 'units_sold', 'avg_rating'.",
                0.0,
            )
        cleaned_args["sort_by"] = raw_sort

    # Fresh per-request isolated ToolExecutionContext scoped strictly to server config.
    context = ToolExecutionContext(
        allowed_tables=settings.allowed_tables,
        blocked_columns=settings.blocked_columns,
        role_name=settings.role_name,
    )
    _, tool_map = build_skill_business_tools(
        unlocked_tool_names=[tool_name],
        context=context,
        retriever=None,  # type: ignore[arg-type]  # SQL-only tools never touch Neo4j/embedder.
        sql_validator=sql_validator,
        sql_executor=sql_executor,
    )
    structured_tool = tool_map.get(tool_name)
    if structured_tool is None:
        return _sanitize_error_response(
            tool_name, "unavailable", "Requested tool adapter is unavailable.", 0.0
        )

    try:
        raw_output = structured_tool.invoke(cleaned_args)
    except Exception as exc:
        ms = (time.monotonic() - t0) * 1000.0
        log_event(
            logger,
            logging.WARNING,
            "business_mcp.tool_validation_failed",
            tool=tool_name,
            error=type(exc).__name__,
            duration_ms=round(ms, 2),
        )
        return _sanitize_error_response(
            tool_name,
            "invalid_arguments",
            f"Invalid arguments for '{tool_name}'. Please check parameter types and limits.",
            ms,
        )

    ms = (time.monotonic() - t0) * 1000.0
    try:
        parsed = json.loads(str(raw_output))
    except (ValueError, TypeError):
        log_event(
            logger,
            logging.ERROR,
            "business_mcp.malformed_tool_output",
            tool=tool_name,
            duration_ms=round(ms, 2),
        )
        return _sanitize_error_response(
            tool_name, "internal_error", "Tool returned an unexpected response format.", ms
        )

    status = str(parsed.get("status") or "")
    if status == "validation_error":
        log_event(
            logger,
            logging.WARNING,
            "business_mcp.sql_validation_rejected",
            tool=tool_name,
            duration_ms=round(ms, 2),
        )
        return _sanitize_error_response(
            tool_name,
            "forbidden",
            "Query blocked by server-side security or database restrictions.",
            ms,
        )
    if status != "ok":
        log_event(
            logger,
            logging.ERROR,
            "business_mcp.tool_execution_error",
            tool=tool_name,
            duration_ms=round(ms, 2),
        )
        return _sanitize_error_response(
            tool_name,
            "service_unavailable",
            "The catalog database query could not be completed right now. Please try again later.",
            ms,
        )

    rows = list(parsed.get("rows_preview") or [])
    row_count = int(parsed.get("row_count") or len(rows))
    truncated = bool(parsed.get("truncated") or False) or (len(rows) < row_count)
    log_event(
        logger,
        logging.INFO,
        "business_mcp.tool_completed",
        tool=tool_name,
        row_count=row_count,
        truncated=truncated,
        duration_ms=round(ms, 2),
    )
    return json.dumps(
        {
            "status": "ok",
            "tool": tool_name,
            "columns": list(parsed.get("columns") or []),
            "rows": rows,
            "row_count": row_count,
            "truncated": truncated,
            "duration_ms": round(ms, 2),
        },
        default=str,
        ensure_ascii=False,
    )
