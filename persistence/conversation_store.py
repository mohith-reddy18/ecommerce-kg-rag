"""PostgreSQL persistent conversation, thread, and session repository (and in-memory test double)."""

from __future__ import annotations

import datetime
import json
import os
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator, Protocol

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb
from psycopg_pool import PoolTimeout

from db.pg_connection import PostgresConnectionError, PostgresPoolManager
from persistence.schema import (
    APP_SCHEMA_NAME,
    DEFAULT_SESSION_TTL_SECONDS,
    ensure_app_persistence_tables,
)


def resolve_session_ttl_seconds() -> int:
    raw = os.environ.get("SESSION_TTL_SECONDS") or os.environ.get("COOKIE_MAX_AGE_SECONDS") or ""
    if raw.strip():
        try:
            return max(60, int(raw.strip()))
        except ValueError:
            pass
    return DEFAULT_SESSION_TTL_SECONDS


def _normalize_uuid(candidate: str | None) -> str | None:
    if not candidate or not isinstance(candidate, str):
        return None
    try:
        return str(uuid.UUID(candidate.strip()))
    except ValueError:
        return None


class ThreadNotFoundError(LookupError):
    """Raised when a thread does not exist or is not owned by the active session."""


@dataclass(frozen=True)
class ThreadRecord:
    thread_id: str
    session_id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int = 0


@dataclass(frozen=True)
class MessageRecord:
    message_id: str
    thread_id: str
    role: str
    content: str
    metadata_json: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    client_request_id: str | None = None


class ConversationRepository(Protocol):
    def ensure_schema(self) -> None: ...
    def validate_session(self, candidate_session_id: str | None) -> bool: ...
    def ensure_session(self, candidate_session_id: str | None) -> tuple[str, bool]: ...
    def revoke_session(self, session_id: str | None) -> bool: ...
    def cleanup_expired_sessions(self, grace_seconds: int = 86400) -> int: ...
    def create_thread(self, session_id: str, title: str | None = None) -> ThreadRecord: ...
    def list_threads(self, session_id: str) -> list[ThreadRecord]: ...
    def get_thread(self, session_id: str, thread_id: str) -> ThreadRecord: ...
    def get_thread_messages(self, session_id: str, thread_id: str) -> list[MessageRecord]: ...
    def get_recent_history(self, session_id: str, thread_id: str, limit: int = 12) -> list[dict[str, str]]: ...
    def get_cached_assistant_response(
        self, session_id: str, thread_id: str, client_request_id: str
    ) -> dict[str, Any] | None: ...
    def save_turn_messages(
        self,
        *,
        session_id: str,
        thread_id: str,
        user_content: str,
        assistant_content: str,
        assistant_metadata: dict[str, Any],
        client_request_id: str | None = None,
    ) -> tuple[MessageRecord, MessageRecord]: ...
    def delete_thread(self, session_id: str, thread_id: str) -> bool: ...
    def get_session_persona_skills(self, session_id: str) -> dict[str, list[str]]: ...
    def set_session_persona_skills(
        self, session_id: str, persona_id: str, skill_ids: list[str]
    ) -> list[str]: ...
    def reset_session_persona_skills(self, session_id: str, persona_id: str) -> None: ...


def _iso(val: Any) -> str:
    if isinstance(val, datetime.datetime):
        return val.isoformat()
    return str(val or "")


def _default_title_from_question(question: str) -> str:
    cleaned = " ".join((question or "").split()).strip()
    if not cleaned:
        return "New Conversation"
    if len(cleaned) <= 64:
        return cleaned
    return cleaned[:61].rstrip() + "..."


class PostgresConversationStore:
    """Transactional PostgreSQL store for sessions, threads, and chat messages."""

    def __init__(
        self,
        pg_pool: PostgresPoolManager,
        schema_name: str = APP_SCHEMA_NAME,
        session_ttl_seconds: int | None = None,
    ) -> None:
        self._pool = pg_pool
        self._schema = schema_name.strip() or APP_SCHEMA_NAME
        self._session_ttl_seconds = (
            max(60, int(session_ttl_seconds))
            if session_ttl_seconds is not None
            else resolve_session_ttl_seconds()
        )
        self._schema_initialized = False

    def ensure_schema(self) -> None:
        if self._schema_initialized:
            return
        with self._pg_connection() as conn:
            ensure_app_persistence_tables(conn, schema_name=self._schema)
        self._schema_initialized = True

    @contextmanager
    def _pg_connection(self) -> Iterator[psycopg.Connection]:
        try:
            with self._pool.connection() as conn:
                yield conn
        except (psycopg.OperationalError, psycopg.InterfaceError, PoolTimeout) as exc:
            raise PostgresConnectionError(
                f"PostgreSQL persistence connection error: {type(exc).__name__}"
            ) from exc

    def validate_session(self, candidate_session_id: str | None) -> bool:
        """Return True iff candidate_session_id exists, is not revoked, and is not expired (UTC)."""
        normalized = _normalize_uuid(candidate_session_id)
        if normalized is None:
            return False
        self.ensure_schema()
        with self._pg_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL("SET LOCAL search_path TO {};").format(sql.Identifier(self._schema))
                )
                cur.execute(
                    """
                    SELECT 1
                    FROM app_sessions
                    WHERE session_id = %s::uuid
                      AND revoked_at IS NULL
                      AND expires_at > CURRENT_TIMESTAMP
                    LIMIT 1;
                    """,
                    (normalized,),
                )
                valid = cur.fetchone() is not None
            conn.rollback()
        return valid

    def ensure_session(self, candidate_session_id: str | None) -> tuple[str, bool]:
        """Validate active non-expired/non-revoked session or issue a new UUID session with UTC TTL."""
        self.ensure_schema()
        normalized = _normalize_uuid(candidate_session_id)
        with self._pg_connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        sql.SQL("SET LOCAL search_path TO {};").format(sql.Identifier(self._schema))
                    )
                    if normalized is not None:
                        cur.execute(
                            """
                            UPDATE app_sessions
                            SET last_seen_at = CURRENT_TIMESTAMP
                            WHERE session_id = %s::uuid
                              AND revoked_at IS NULL
                              AND expires_at > CURRENT_TIMESTAMP
                            RETURNING session_id::text AS session_id;
                            """,
                            (normalized,),
                        )
                        row = cur.fetchone()
                        if row is not None:
                            conn.commit()
                            return str(row["session_id"]), False

                    new_sid = str(uuid.uuid4())
                    cur.execute(
                        """
                        INSERT INTO app_sessions (session_id, created_at, last_seen_at, expires_at, revoked_at)
                        VALUES (
                            %s::uuid,
                            CURRENT_TIMESTAMP,
                            CURRENT_TIMESTAMP,
                            CURRENT_TIMESTAMP + make_interval(secs => %s),
                            NULL
                        )
                        RETURNING session_id::text AS session_id;
                        """,
                        (new_sid, self._session_ttl_seconds),
                    )
                    created = cur.fetchone()
                conn.commit()
                return str(created["session_id"]), True
            except Exception:
                conn.rollback()
                raise

    def revoke_session(self, session_id: str | None) -> bool:
        """Atomically revoke a session so it can never be reused even with a valid cookie signature."""
        normalized = _normalize_uuid(session_id)
        if normalized is None:
            return False
        self.ensure_schema()
        with self._pg_connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        sql.SQL("SET LOCAL search_path TO {};").format(sql.Identifier(self._schema))
                    )
                    cur.execute(
                        """
                        UPDATE app_sessions
                        SET revoked_at = CURRENT_TIMESTAMP
                        WHERE session_id = %s::uuid
                          AND revoked_at IS NULL
                        RETURNING session_id::text AS session_id;
                        """,
                        (normalized,),
                    )
                    revoked = cur.fetchone() is not None
                conn.commit()
                return revoked
            except Exception:
                conn.rollback()
                raise

    def cleanup_expired_sessions(self, grace_seconds: int = 86400) -> int:
        """Safely delete expired or long-revoked sessions without touching active sessions."""
        self.ensure_schema()
        safe_grace = max(0, int(grace_seconds))
        with self._pg_connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        sql.SQL("SET LOCAL search_path TO {};").format(sql.Identifier(self._schema))
                    )
                    cur.execute(
                        """
                        DELETE FROM app_sessions
                        WHERE expires_at <= CURRENT_TIMESTAMP
                           OR (revoked_at IS NOT NULL AND revoked_at <= CURRENT_TIMESTAMP - make_interval(secs => %s));
                        """,
                        (safe_grace,),
                    )
                    deleted_count = int(cur.rowcount or 0)
                conn.commit()
                return deleted_count
            except Exception:
                conn.rollback()
                raise

    def create_thread(self, session_id: str, title: str | None = None) -> ThreadRecord:
        self.ensure_schema()
        thread_id = str(uuid.uuid4())
        resolved_title = (title or "").strip() or "New Conversation"
        with self._pg_connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        sql.SQL("SET LOCAL search_path TO {};").format(sql.Identifier(self._schema))
                    )
                    cur.execute(
                        """
                        INSERT INTO chat_threads (thread_id, session_id, title)
                        VALUES (%s::uuid, %s::uuid, %s)
                        RETURNING thread_id::text, session_id::text, title, created_at, updated_at;
                        """,
                        (thread_id, session_id, resolved_title),
                    )
                    row = cur.fetchone()
                conn.commit()
            except Exception:
                conn.rollback()
                raise
        return ThreadRecord(
            thread_id=str(row["thread_id"]),
            session_id=str(row["session_id"]),
            title=str(row["title"]),
            created_at=_iso(row["created_at"]),
            updated_at=_iso(row["updated_at"]),
            message_count=0,
        )

    def list_threads(self, session_id: str) -> list[ThreadRecord]:
        self.ensure_schema()
        with self._pg_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL("SET LOCAL search_path TO {};").format(sql.Identifier(self._schema))
                )
                cur.execute(
                    """
                    SELECT
                        t.thread_id::text AS thread_id,
                        t.session_id::text AS session_id,
                        t.title,
                        t.created_at,
                        t.updated_at,
                        COUNT(m.message_id)::integer AS message_count
                    FROM chat_threads AS t
                    LEFT JOIN chat_messages AS m ON m.thread_id = t.thread_id
                    WHERE t.session_id = %s::uuid
                    GROUP BY t.thread_id, t.session_id, t.title, t.created_at, t.updated_at
                    ORDER BY t.updated_at DESC, t.created_at DESC;
                    """,
                    (session_id,),
                )
                rows = cur.fetchall()
            conn.rollback()
        return [
            ThreadRecord(
                thread_id=str(r["thread_id"]),
                session_id=str(r["session_id"]),
                title=str(r["title"]),
                created_at=_iso(r["created_at"]),
                updated_at=_iso(r["updated_at"]),
                message_count=int(r["message_count"]),
            )
            for r in rows
        ]

    def get_thread(self, session_id: str, thread_id: str) -> ThreadRecord:
        self.ensure_schema()
        try:
            normalized_tid = str(uuid.UUID(thread_id))
        except ValueError as exc:
            raise ThreadNotFoundError("Invalid thread ID format.") from exc

        with self._pg_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL("SET LOCAL search_path TO {};").format(sql.Identifier(self._schema))
                )
                cur.execute(
                    """
                    SELECT
                        t.thread_id::text AS thread_id,
                        t.session_id::text AS session_id,
                        t.title,
                        t.created_at,
                        t.updated_at,
                        COUNT(m.message_id)::integer AS message_count
                    FROM chat_threads AS t
                    LEFT JOIN chat_messages AS m ON m.thread_id = t.thread_id
                    WHERE t.thread_id = %s::uuid AND t.session_id = %s::uuid
                    GROUP BY t.thread_id, t.session_id, t.title, t.created_at, t.updated_at;
                    """,
                    (normalized_tid, session_id),
                )
                row = cur.fetchone()
            conn.rollback()
        if row is None:
            raise ThreadNotFoundError("Conversation thread not found for this session.")
        return ThreadRecord(
            thread_id=str(row["thread_id"]),
            session_id=str(row["session_id"]),
            title=str(row["title"]),
            created_at=_iso(row["created_at"]),
            updated_at=_iso(row["updated_at"]),
            message_count=int(row["message_count"]),
        )

    def get_thread_messages(self, session_id: str, thread_id: str) -> list[MessageRecord]:
        self.get_thread(session_id, thread_id)
        with self._pg_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL("SET LOCAL search_path TO {};").format(sql.Identifier(self._schema))
                )
                cur.execute(
                    """
                    SELECT
                        message_id::text AS message_id,
                        thread_id::text AS thread_id,
                        role,
                        content,
                        metadata_json,
                        client_request_id,
                        created_at
                    FROM chat_messages
                    WHERE thread_id = %s::uuid
                    ORDER BY created_at ASC,
                             CASE WHEN role = 'user' THEN 0 ELSE 1 END ASC,
                             message_id ASC;
                    """,
                    (thread_id,),
                )
                rows = cur.fetchall()
            conn.rollback()
        return [
            MessageRecord(
                message_id=str(r["message_id"]),
                thread_id=str(r["thread_id"]),
                role=str(r["role"]),
                content=str(r["content"]),
                metadata_json=dict(r["metadata_json"] or {}),
                created_at=_iso(r["created_at"]),
                client_request_id=r["client_request_id"],
            )
            for r in rows
        ]

    def get_recent_history(self, session_id: str, thread_id: str, limit: int = 12) -> list[dict[str, str]]:
        messages = self.get_thread_messages(session_id, thread_id)
        recent = messages[-limit:] if limit > 0 else messages
        return [{"role": m.role, "content": m.content} for m in recent]

    def get_cached_assistant_response(
        self,
        session_id: str,
        thread_id: str,
        client_request_id: str,
    ) -> dict[str, Any] | None:
        if not client_request_id:
            return None
        self.get_thread(session_id, thread_id)
        with self._pg_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL("SET LOCAL search_path TO {};").format(sql.Identifier(self._schema))
                )
                cur.execute(
                    """
                    SELECT metadata_json
                    FROM chat_messages
                    WHERE thread_id = %s::uuid
                      AND role = 'assistant'
                      AND client_request_id = %s
                    LIMIT 1;
                    """,
                    (thread_id, client_request_id),
                )
                row = cur.fetchone()
            conn.rollback()
        if row and isinstance(row.get("metadata_json"), dict):
            return dict(row["metadata_json"])
        return None

    def save_turn_messages(
        self,
        *,
        session_id: str,
        thread_id: str,
        user_content: str,
        assistant_content: str,
        assistant_metadata: dict[str, Any],
        client_request_id: str | None = None,
    ) -> tuple[MessageRecord, MessageRecord]:
        """Persist user and assistant messages atomically and update thread title/timestamp."""
        self.ensure_schema()
        user_msg_id = str(uuid.uuid4())
        asst_msg_id = str(uuid.uuid4())
        clean_req_id = (client_request_id or "").strip() or None
        suggested_title = _default_title_from_question(user_content)

        with self._pg_connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        sql.SQL("SET LOCAL search_path TO {};").format(sql.Identifier(self._schema))
                    )
                    cur.execute(
                        """
                        SELECT thread_id::text, title
                        FROM chat_threads
                        WHERE thread_id = %s::uuid AND session_id = %s::uuid
                        FOR UPDATE;
                        """,
                        (thread_id, session_id),
                    )
                    t_row = cur.fetchone()
                    if t_row is None:
                        raise ThreadNotFoundError("Conversation thread not found for this session.")

                    cur.execute(
                        """
                        SELECT MAX(created_at) AS max_ts
                        FROM chat_messages
                        WHERE thread_id = %s::uuid;
                        """,
                        (thread_id,),
                    )
                    max_row = cur.fetchone()
                    now_ts = datetime.datetime.now(datetime.timezone.utc)
                    max_ts = max_row["max_ts"] if max_row else None
                    if max_ts is not None and max_ts >= now_ts:
                        user_created_at = max_ts + datetime.timedelta(microseconds=2)
                    else:
                        user_created_at = now_ts
                    asst_created_at = user_created_at + datetime.timedelta(microseconds=1)

                    cur.execute(
                        """
                        INSERT INTO chat_messages (
                            message_id, thread_id, role, content, metadata_json, client_request_id, created_at
                        )
                        VALUES (%s::uuid, %s::uuid, 'user', %s, %s, %s, %s)
                        ON CONFLICT (thread_id, role, client_request_id)
                        WHERE client_request_id IS NOT NULL
                        DO UPDATE SET content = EXCLUDED.content
                        RETURNING message_id::text, thread_id::text, role, content, metadata_json, client_request_id, created_at;
                        """,
                        (user_msg_id, thread_id, user_content, Jsonb({}), clean_req_id, user_created_at),
                    )
                    u_row = cur.fetchone()

                    cur.execute(
                        """
                        INSERT INTO chat_messages (
                            message_id, thread_id, role, content, metadata_json, client_request_id, created_at
                        )
                        VALUES (%s::uuid, %s::uuid, 'assistant', %s, %s, %s, %s)
                        ON CONFLICT (thread_id, role, client_request_id)
                        WHERE client_request_id IS NOT NULL
                        DO UPDATE SET
                            content = EXCLUDED.content,
                            metadata_json = EXCLUDED.metadata_json
                        RETURNING message_id::text, thread_id::text, role, content, metadata_json, client_request_id, created_at;
                        """,
                        (
                            asst_msg_id,
                            thread_id,
                            assistant_content,
                            Jsonb(json.loads(json.dumps(assistant_metadata, default=str))),
                            clean_req_id,
                            asst_created_at,
                        ),
                    )
                    a_row = cur.fetchone()

                    cur.execute(
                        """
                        UPDATE chat_threads
                        SET updated_at = CURRENT_TIMESTAMP,
                            title = CASE
                                WHEN title = 'New Conversation' THEN %s
                                ELSE title
                            END
                        WHERE thread_id = %s::uuid AND session_id = %s::uuid;
                        """,
                        (suggested_title, thread_id, session_id),
                    )
                conn.commit()
            except Exception:
                conn.rollback()
                raise

        return (
            MessageRecord(
                message_id=str(u_row["message_id"]),
                thread_id=str(u_row["thread_id"]),
                role="user",
                content=str(u_row["content"]),
                metadata_json=dict(u_row["metadata_json"] or {}),
                created_at=_iso(u_row["created_at"]),
                client_request_id=u_row["client_request_id"],
            ),
            MessageRecord(
                message_id=str(a_row["message_id"]),
                thread_id=str(a_row["thread_id"]),
                role="assistant",
                content=str(a_row["content"]),
                metadata_json=dict(a_row["metadata_json"] or {}),
                created_at=_iso(a_row["created_at"]),
                client_request_id=a_row["client_request_id"],
            ),
        )

    def delete_thread(self, session_id: str, thread_id: str) -> bool:
        self.ensure_schema()
        try:
            normalized_tid = str(uuid.UUID(thread_id))
        except ValueError as exc:
            raise ThreadNotFoundError("Invalid thread ID format.") from exc

        with self._pg_connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        sql.SQL("SET LOCAL search_path TO {};").format(sql.Identifier(self._schema))
                    )
                    cur.execute(
                        """
                        DELETE FROM chat_threads
                        WHERE thread_id = %s::uuid AND session_id = %s::uuid
                        RETURNING thread_id::text;
                        """,
                        (normalized_tid, session_id),
                    )
                    deleted = cur.fetchone() is not None
                conn.commit()
            except Exception:
                conn.rollback()
                raise

        if not deleted:
            raise ThreadNotFoundError("Conversation thread not found for this session.")
        return True

    def get_session_persona_skills(self, session_id: str) -> dict[str, list[str]]:
        normalized = _normalize_uuid(session_id)
        if normalized is None:
            return {}
        self.ensure_schema()
        with self._pg_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL("SET LOCAL search_path TO {};").format(sql.Identifier(self._schema))
                )
                cur.execute(
                    """
                    SELECT persona_id, skill_ids_json
                    FROM app_session_persona_skills
                    WHERE session_id = %s::uuid
                    """,
                    (normalized,),
                )
                rows = cur.fetchall()
            conn.commit()
        result: dict[str, list[str]] = {}
        for row in rows:
            pid = str(row["persona_id"] if isinstance(row, dict) else row[0])
            raw_skills = row["skill_ids_json"] if isinstance(row, dict) else row[1]
            if isinstance(raw_skills, str):
                raw_skills = json.loads(raw_skills)
            if isinstance(raw_skills, list):
                result[pid] = [str(s) for s in raw_skills]
        return result

    def set_session_persona_skills(
        self, session_id: str, persona_id: str, skill_ids: list[str]
    ) -> list[str]:
        normalized = _normalize_uuid(session_id)
        if normalized is None:
            raise ValueError("Invalid session_id.")
        self.ensure_schema()
        cleaned = list(dict.fromkeys(str(s).strip().lower() for s in skill_ids if str(s).strip()))
        with self._pg_connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        sql.SQL("SET LOCAL search_path TO {};").format(sql.Identifier(self._schema))
                    )
                    cur.execute(
                        """
                        INSERT INTO app_session_persona_skills (session_id, persona_id, skill_ids_json, updated_at)
                        VALUES (%s::uuid, %s, %s, CURRENT_TIMESTAMP)
                        ON CONFLICT (session_id, persona_id)
                        DO UPDATE SET skill_ids_json = EXCLUDED.skill_ids_json,
                                      updated_at = CURRENT_TIMESTAMP
                        """,
                        (normalized, persona_id.strip().lower(), Jsonb(cleaned)),
                    )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
        return cleaned

    def reset_session_persona_skills(self, session_id: str, persona_id: str) -> None:
        normalized = _normalize_uuid(session_id)
        if normalized is None:
            return
        self.ensure_schema()
        with self._pg_connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        sql.SQL("SET LOCAL search_path TO {};").format(sql.Identifier(self._schema))
                    )
                    cur.execute(
                        """
                        DELETE FROM app_session_persona_skills
                        WHERE session_id = %s::uuid AND persona_id = %s
                        """,
                        (normalized, persona_id.strip().lower()),
                    )
                conn.commit()
            except Exception:
                conn.rollback()
                raise


class InMemoryConversationStore:
    """Thread-safe in-memory conversation store for isolated unit/mock FastAPI tests."""

    def __init__(self, session_ttl_seconds: int | None = None) -> None:
        self._lock = threading.Lock()
        self._session_ttl_seconds = (
            max(60, int(session_ttl_seconds))
            if session_ttl_seconds is not None
            else resolve_session_ttl_seconds()
        )
        # session_id -> {"created_at": dt, "last_seen_at": dt, "expires_at": dt, "revoked_at": dt | None}
        self._sessions: dict[str, dict[str, datetime.datetime | None]] = {}
        self._threads: dict[str, ThreadRecord] = {}
        self._messages: dict[str, list[MessageRecord]] = {}
        self._persona_skills: dict[str, dict[str, list[str]]] = {}

    def ensure_schema(self) -> None:
        return None

    def _is_active_locked(self, sid: str, now: datetime.datetime) -> bool:
        meta = self._sessions.get(sid)
        if not meta:
            return False
        if meta.get("revoked_at") is not None:
            return False
        exp = meta.get("expires_at")
        return exp is not None and exp > now

    def validate_session(self, candidate_session_id: str | None) -> bool:
        normalized = _normalize_uuid(candidate_session_id)
        if normalized is None:
            return False
        now = datetime.datetime.now(datetime.timezone.utc)
        with self._lock:
            return self._is_active_locked(normalized, now)

    def ensure_session(self, candidate_session_id: str | None) -> tuple[str, bool]:
        normalized = _normalize_uuid(candidate_session_id)
        now = datetime.datetime.now(datetime.timezone.utc)
        with self._lock:
            if normalized is not None and self._is_active_locked(normalized, now):
                self._sessions[normalized]["last_seen_at"] = now
                return normalized, False
            new_sid = str(uuid.uuid4())
            self._sessions[new_sid] = {
                "created_at": now,
                "last_seen_at": now,
                "expires_at": now + datetime.timedelta(seconds=self._session_ttl_seconds),
                "revoked_at": None,
            }
            return new_sid, True

    def revoke_session(self, session_id: str | None) -> bool:
        normalized = _normalize_uuid(session_id)
        if normalized is None:
            return False
        now = datetime.datetime.now(datetime.timezone.utc)
        with self._lock:
            meta = self._sessions.get(normalized)
            if not meta or meta.get("revoked_at") is not None:
                return False
            meta["revoked_at"] = now
            return True

    def cleanup_expired_sessions(self, grace_seconds: int = 86400) -> int:
        now = datetime.datetime.now(datetime.timezone.utc)
        cutoff_revoked = now - datetime.timedelta(seconds=max(0, int(grace_seconds)))
        removed = 0
        with self._lock:
            to_delete = [
                sid
                for sid, meta in self._sessions.items()
                if (meta.get("expires_at") is not None and meta["expires_at"] <= now)
                or (meta.get("revoked_at") is not None and meta["revoked_at"] <= cutoff_revoked)
            ]
            for sid in to_delete:
                self._sessions.pop(sid, None)
                dead_tids = [tid for tid, t in self._threads.items() if t.session_id == sid]
                for tid in dead_tids:
                    self._threads.pop(tid, None)
                    self._messages.pop(tid, None)
                self._persona_skills.pop(sid, None)
                removed += 1
        return removed

    def create_thread(self, session_id: str, title: str | None = None) -> ThreadRecord:
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        tid = str(uuid.uuid4())
        rec = ThreadRecord(
            thread_id=tid,
            session_id=session_id,
            title=(title or "").strip() or "New Conversation",
            created_at=now,
            updated_at=now,
            message_count=0,
        )
        with self._lock:
            self._threads[tid] = rec
            self._messages[tid] = []
        return rec

    def list_threads(self, session_id: str) -> list[ThreadRecord]:
        with self._lock:
            items = [
                ThreadRecord(
                    thread_id=t.thread_id,
                    session_id=t.session_id,
                    title=t.title,
                    created_at=t.created_at,
                    updated_at=t.updated_at,
                    message_count=len(self._messages.get(t.thread_id, [])),
                )
                for t in self._threads.values()
                if t.session_id == session_id
            ]
        return sorted(items, key=lambda t: t.updated_at, reverse=True)

    def get_thread(self, session_id: str, thread_id: str) -> ThreadRecord:
        with self._lock:
            rec = self._threads.get(thread_id)
            if rec is None or rec.session_id != session_id:
                raise ThreadNotFoundError("Conversation thread not found for this session.")
            return ThreadRecord(
                thread_id=rec.thread_id,
                session_id=rec.session_id,
                title=rec.title,
                created_at=rec.created_at,
                updated_at=rec.updated_at,
                message_count=len(self._messages.get(thread_id, [])),
            )

    def get_thread_messages(self, session_id: str, thread_id: str) -> list[MessageRecord]:
        self.get_thread(session_id, thread_id)
        with self._lock:
            return list(self._messages.get(thread_id, []))

    def get_recent_history(self, session_id: str, thread_id: str, limit: int = 12) -> list[dict[str, str]]:
        msgs = self.get_thread_messages(session_id, thread_id)
        recent = msgs[-limit:] if limit > 0 else msgs
        return [{"role": m.role, "content": m.content} for m in recent]

    def get_cached_assistant_response(
        self, session_id: str, thread_id: str, client_request_id: str
    ) -> dict[str, Any] | None:
        if not client_request_id:
            return None
        for m in self.get_thread_messages(session_id, thread_id):
            if m.role == "assistant" and m.client_request_id == client_request_id:
                return dict(m.metadata_json)
        return None

    def save_turn_messages(
        self,
        *,
        session_id: str,
        thread_id: str,
        user_content: str,
        assistant_content: str,
        assistant_metadata: dict[str, Any],
        client_request_id: str | None = None,
    ) -> tuple[MessageRecord, MessageRecord]:
        with self._lock:
            rec = self._threads.get(thread_id)
            if rec is None or rec.session_id != session_id:
                raise ThreadNotFoundError("Conversation thread not found for this session.")
            msgs = self._messages.setdefault(thread_id, [])
            if client_request_id:
                existing_u = next(
                    (m for m in msgs if m.role == "user" and m.client_request_id == client_request_id),
                    None,
                )
                existing_a = next(
                    (m for m in msgs if m.role == "assistant" and m.client_request_id == client_request_id),
                    None,
                )
                if existing_u and existing_a:
                    return existing_u, existing_a

            now_dt = datetime.datetime.now(datetime.timezone.utc)
            user_ts = now_dt.isoformat()
            asst_ts = (now_dt + datetime.timedelta(microseconds=1)).isoformat()
            u_rec = MessageRecord(
                message_id=str(uuid.uuid4()),
                thread_id=thread_id,
                role="user",
                content=user_content,
                metadata_json={},
                created_at=user_ts,
                client_request_id=client_request_id,
            )
            a_rec = MessageRecord(
                message_id=str(uuid.uuid4()),
                thread_id=thread_id,
                role="assistant",
                content=assistant_content,
                metadata_json=dict(assistant_metadata),
                created_at=asst_ts,
                client_request_id=client_request_id,
            )
            msgs.extend([u_rec, a_rec])
            new_title = _default_title_from_question(user_content) if rec.title == "New Conversation" else rec.title
            self._threads[thread_id] = ThreadRecord(
                thread_id=rec.thread_id,
                session_id=rec.session_id,
                title=new_title,
                created_at=rec.created_at,
                updated_at=asst_ts,
                message_count=len(msgs),
            )
            return u_rec, a_rec

    def delete_thread(self, session_id: str, thread_id: str) -> bool:
        with self._lock:
            rec = self._threads.get(thread_id)
            if rec is None or rec.session_id != session_id:
                raise ThreadNotFoundError("Conversation thread not found for this session.")
            del self._threads[thread_id]
            self._messages.pop(thread_id, None)
            return True

    def get_session_persona_skills(self, session_id: str) -> dict[str, list[str]]:
        with self._lock:
            overrides = self._persona_skills.get(session_id) or {}
            return {k: list(v) for k, v in overrides.items()}

    def set_session_persona_skills(
        self, session_id: str, persona_id: str, skill_ids: list[str]
    ) -> list[str]:
        cleaned = list(dict.fromkeys(str(s).strip().lower() for s in skill_ids if str(s).strip()))
        with self._lock:
            bucket = self._persona_skills.setdefault(session_id, {})
            bucket[persona_id.strip().lower()] = cleaned
            return list(cleaned)

    def reset_session_persona_skills(self, session_id: str, persona_id: str) -> None:
        with self._lock:
            bucket = self._persona_skills.get(session_id)
            if bucket is not None:
                bucket.pop(persona_id.strip().lower(), None)

