"""PostgreSQL DDL for isolated application sessions (with TTL/revocation), threads, and messages."""

from __future__ import annotations

import psycopg
from psycopg import sql

APP_SCHEMA_NAME = "app"
DEFAULT_SESSION_TTL_SECONDS = 30 * 24 * 60 * 60  # 30 days

APP_TABLE_STATEMENTS: list[str] = [
    """
    CREATE TABLE IF NOT EXISTS app_sessions (
        session_id UUID PRIMARY KEY,
        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        last_seen_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        expires_at TIMESTAMPTZ NOT NULL DEFAULT (CURRENT_TIMESTAMP + INTERVAL '30 days'),
        revoked_at TIMESTAMPTZ NULL
    );
    """,
    # Idempotent upgrade for legacy app_sessions tables created before expires_at / revoked_at.
    """
    ALTER TABLE app_sessions
        ADD COLUMN IF NOT EXISTS expires_at TIMESTAMPTZ
            NOT NULL DEFAULT (CURRENT_TIMESTAMP + INTERVAL '30 days');
    """,
    """
    ALTER TABLE app_sessions
        ADD COLUMN IF NOT EXISTS revoked_at TIMESTAMPTZ NULL;
    """,
    """
    UPDATE app_sessions
    SET expires_at = COALESCE(last_seen_at, created_at, CURRENT_TIMESTAMP) + INTERVAL '30 days'
    WHERE expires_at IS NULL;
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_app_sessions_expires_at
        ON app_sessions (expires_at);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_app_sessions_active
        ON app_sessions (session_id)
        WHERE revoked_at IS NULL;
    """,
    """
    CREATE TABLE IF NOT EXISTS chat_threads (
        thread_id UUID PRIMARY KEY,
        session_id UUID NOT NULL REFERENCES app_sessions(session_id) ON DELETE CASCADE,
        title TEXT NOT NULL DEFAULT 'New Conversation',
        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_chat_threads_session_updated
        ON chat_threads (session_id, updated_at DESC);
    """,
    """
    CREATE TABLE IF NOT EXISTS chat_messages (
        message_id UUID PRIMARY KEY,
        thread_id UUID NOT NULL REFERENCES chat_threads(thread_id) ON DELETE CASCADE,
        role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
        content TEXT NOT NULL,
        metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
        client_request_id TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_chat_messages_thread_created
        ON chat_messages (thread_id, created_at ASC, message_id ASC);
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_chat_messages_idempotency
        ON chat_messages (thread_id, role, client_request_id)
        WHERE client_request_id IS NOT NULL;
    """,
    """
    CREATE TABLE IF NOT EXISTS app_session_persona_skills (
        session_id UUID NOT NULL REFERENCES app_sessions(session_id) ON DELETE CASCADE,
        persona_id TEXT NOT NULL,
        skill_ids_json JSONB NOT NULL DEFAULT '[]'::jsonb,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY (session_id, persona_id)
    );
    """,
]


def ensure_app_persistence_tables(
    conn: psycopg.Connection,
    schema_name: str = APP_SCHEMA_NAME,
) -> None:
    """Create/upgrade the isolated app schema and conversation tables idempotently."""
    schema_ident = sql.Identifier(schema_name)
    with conn.cursor() as cur:
        cur.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {};").format(schema_ident))
        cur.execute(sql.SQL("SET LOCAL search_path TO {};").format(schema_ident))
        for stmt in APP_TABLE_STATEMENTS:
            cur.execute(stmt)
    conn.commit()
