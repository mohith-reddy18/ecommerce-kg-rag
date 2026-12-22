"""Safe read-only PostgreSQL query executor with statement timeouts and JSON-safe row serialization."""

from __future__ import annotations

import datetime
import decimal
import time
from dataclasses import dataclass, field
from typing import Any

import psycopg
from psycopg import sql as pg_sql

from db.pg_connection import PostgresConfigError, PostgresConnectionError, PostgresPoolManager
from sql_guard.validator import ValidatedSQL

DEFAULT_TIMEOUT_SECONDS = 5.0


def _serialize_cell(value: Any) -> Any:
    """Convert PostgreSQL column types (Decimal, datetime, etc.) to JSON-safe primitives."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, decimal.Decimal):
        return float(value)
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace")
    return str(value)


@dataclass
class SQLExecutionResult:
    """Structured result of executing a validated read-only PostgreSQL query."""

    success: bool
    sql: str
    columns: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    row_count: int = 0
    duration_ms: float = 0.0
    truncated: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "sql": self.sql,
            "columns": self.columns,
            "rows": self.rows,
            "row_count": self.row_count,
            "duration_ms": round(self.duration_ms, 2),
            "truncated": self.truncated,
            "error": self.error,
        }


class ReadOnlyPostgresExecutor:
    """Executes pre-validated SQL against PostgreSQL using a least-privilege read-only role."""

    def __init__(
        self,
        pg_pool: PostgresPoolManager | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        schema_name: str = "public",
    ) -> None:
        self._pool = pg_pool
        self._owns_pool = pg_pool is None
        self.timeout_seconds = max(0.001, float(timeout_seconds))
        self.schema_name = schema_name.strip() or "public"

    def _get_pool(self) -> PostgresPoolManager:
        if self._pool is None:
            self._pool = PostgresPoolManager(readonly=True)
            self._owns_pool = True
        return self._pool

    def execute(self, validated: ValidatedSQL) -> SQLExecutionResult:
        """Execute a ValidatedSQL object inside a READ ONLY transaction with statement_timeout."""
        if not isinstance(validated, ValidatedSQL):
            raise TypeError("ReadOnlyPostgresExecutor.execute() requires a ValidatedSQL instance.")

        timeout_ms = max(1, int(round(self.timeout_seconds * 1000)))
        start = time.monotonic()

        try:
            pool = self._get_pool()
            with pool.connection() as conn:
                try:
                    with conn.cursor() as cur:
                        cur.execute("BEGIN READ ONLY;")
                        cur.execute(f"SET LOCAL statement_timeout = {timeout_ms};")
                        cur.execute(
                            pg_sql.SQL("SET LOCAL search_path TO {};").format(
                                pg_sql.Identifier(self.schema_name)
                            )
                        )
                        if validated.parameters:
                            cur.execute(validated.validated_sql, validated.parameters)
                        else:
                            cur.execute(validated.validated_sql)

                        columns = [desc.name for desc in (cur.description or [])]
                        fetched = cur.fetchall()
                        rows = [
                            {col: _serialize_cell(row[col]) for col in columns}
                            for row in fetched
                        ]
                        elapsed_ms = (time.monotonic() - start) * 1000.0
                        return SQLExecutionResult(
                            success=True,
                            sql=validated.validated_sql,
                            columns=columns,
                            rows=rows,
                            row_count=len(rows),
                            duration_ms=elapsed_ms,
                            truncated=validated.limit_enforced_by_wrapper
                            and len(rows) >= validated.limit_applied,
                        )
                finally:
                    try:
                        conn.rollback()
                    except psycopg.Error:
                        pass
        except psycopg.errors.QueryCanceled:
            elapsed_ms = (time.monotonic() - start) * 1000.0
            return SQLExecutionResult(
                success=False,
                sql=validated.validated_sql,
                duration_ms=elapsed_ms,
                error=f"Query exceeded the {self.timeout_seconds:.1f}s execution timeout.",
            )
        except psycopg.errors.InsufficientPrivilege as exc:
            elapsed_ms = (time.monotonic() - start) * 1000.0
            return SQLExecutionResult(
                success=False,
                sql=validated.validated_sql,
                duration_ms=elapsed_ms,
                error=f"Read-only database permission denied: {exc.diag.message_primary or type(exc).__name__}",
            )
        except (PostgresConfigError, PostgresConnectionError) as exc:
            elapsed_ms = (time.monotonic() - start) * 1000.0
            return SQLExecutionResult(
                success=False,
                sql=validated.validated_sql,
                duration_ms=elapsed_ms,
                error=str(exc),
            )
        except psycopg.Error as exc:
            elapsed_ms = (time.monotonic() - start) * 1000.0
            msg = exc.diag.message_primary or str(exc)
            if "statement timeout" in msg.lower() or "canceling statement" in msg.lower():
                safe_msg = f"Query exceeded the {self.timeout_seconds:.1f}s execution timeout."
            else:
                safe_msg = f"Database query failed: {msg}"
            return SQLExecutionResult(
                success=False,
                sql=validated.validated_sql,
                duration_ms=elapsed_ms,
                error=safe_msg,
            )

    def close(self) -> None:
        if self._owns_pool and self._pool is not None:
            self._pool.close()
            self._pool = None
