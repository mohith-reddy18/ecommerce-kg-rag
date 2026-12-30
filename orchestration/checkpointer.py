"""Lifecycle-managed LangGraph PostgreSQL checkpointer (PostgresSaver)."""

from __future__ import annotations

import logging
from typing import Any

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from db.pg_connection import PostgresConfig, PostgresConnectionError, load_postgres_config

logger = logging.getLogger(__name__)


class PostgresCheckpointManager:
    """Initializes PostgresSaver once during app startup and closes its pool cleanly on shutdown."""

    def __init__(
        self,
        config: PostgresConfig | None = None,
        min_size: int = 1,
        max_size: int = 3,
    ) -> None:
        self.config = config or load_postgres_config(readonly=False)
        self._min_size = min_size
        self._max_size = max_size
        self._pool: ConnectionPool | None = None
        self._saver: PostgresSaver | None = None
        self._setup_done = False

    def setup(self) -> PostgresSaver:
        """Open pool, create PostgresSaver, and run idempotent checkpoint table setup once."""
        if self._saver is not None and self._setup_done:
            return self._saver

        if self._pool is None:
            try:
                # langgraph-checkpoint-postgres requires autocommit=True and dict_row.
                self._pool = ConnectionPool(
                    conninfo=self.config.dsn,
                    min_size=self._min_size,
                    max_size=self._max_size,
                    timeout=10.0,
                    open=True,
                    kwargs={
                        "autocommit": True,
                        "prepare_threshold": 0,
                        "row_factory": dict_row,
                        "connect_timeout": 5,
                    },
                )
            except Exception as exc:
                raise PostgresConnectionError(
                    f"Failed to open LangGraph checkpoint pool on {self.config.sanitized_target()}: "
                    f"{type(exc).__name__}"
                ) from exc

        if self._saver is None:
            self._saver = PostgresSaver(self._pool)

        if not self._setup_done:
            self._saver.setup()
            self._setup_done = True
            logger.info(
                "LangGraph PostgresSaver initialized on %s",
                self.config.sanitized_target(),
            )
        return self._saver

    def get_saver(self) -> PostgresSaver:
        return self.setup()

    def delete_thread(self, thread_id: str) -> None:
        """Best-effort deletion of checkpoint records when a thread is deleted."""
        if self._saver is None:
            return
        try:
            self._saver.delete_thread(thread_id)
        except Exception as exc:
            logger.warning("Failed deleting LangGraph checkpoints for thread %s: %s", thread_id, exc)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None
        self._saver = None
        self._setup_done = False


def get_checkpoint_delete_fn(checkpointer: Any):
    """Return a clean delete callable for either PostgresSaver or InMemorySaver."""
    if hasattr(checkpointer, "delete_thread"):
        return checkpointer.delete_thread
    return None

