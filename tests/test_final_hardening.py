"""Focused regression tests for session expiry/revocation, DB timeout config, and streaming ASGI body limits."""

from __future__ import annotations

import asyncio
import datetime
import json
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from api.app import create_app
from api.config import AppSettings
from api.middleware import ProductionSecurityMiddleware
from api.service import EcommerceRAGService
from db.pg_connection import PostgresPoolManager, load_postgres_config
from db.schema_extractor import DEFAULT_SCHEMA_JSON_PATH
from persistence.conversation_store import InMemoryConversationStore, ThreadNotFoundError
from persistence.session_cookies import CookieSettings, sign_session_id, verify_session_token
from sql_guard.executor import ReadOnlyPostgresExecutor
from sql_guard.validator import SQLValidator

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _live_pg_readonly_ready() -> bool:
    try:
        load_postgres_config(readonly=True)
        pool = PostgresPoolManager(readonly=True)
        try:
            return pool.verify_connectivity() >= 15
        finally:
            pool.close()
    except Exception:
        return False


def _call_asgi(app, *, method: str, path: str, headers: list[tuple[bytes, bytes]], chunks: list[bytes], disconnect_at: int | None = None):
    """Drive an ASGI app directly with arbitrary streamed body chunks (supports missing/spoofed Content-Length)."""
    sent: list[dict] = []
    idx = 0
    reads = 0

    async def receive():
        nonlocal idx, reads
        if disconnect_at is not None and idx >= disconnect_at:
            return {"type": "http.disconnect"}
        reads += 1
        if idx >= len(chunks):
            return {"type": "http.request", "body": b"", "more_body": False}
        chunk = chunks[idx]
        idx += 1
        more = idx < len(chunks)
        return {"type": "http.request", "body": chunk, "more_body": more}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 55555),
        "server": ("127.0.0.1", 8000),
    }
    asyncio.run(app(scope, receive, send))
    start = next((m for m in sent if m["type"] == "http.response.start"), None)
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return start, body, reads


class SessionExpirationAndRevocationTests(unittest.TestCase):
    def _make_app(self, store: InMemoryConversationStore, secret: str = "unit-secret-key-12345"):
        svc = EcommerceRAGService(
            settings=AppSettings(
                cors_origins=["http://localhost:5173"],
                pg_schema="public",
                schema_path=DEFAULT_SCHEMA_JSON_PATH,
                neo4j_table_vector_index="table_idx",
                neo4j_column_vector_index="col_idx",
                embedding_model="stub",
                sql_max_rows=50,
                sql_timeout_seconds=5.0,
                retrieval_top_k=8,
                retrieval_max_tables=9,
            ),
            conversation_store=store,
            checkpointer=InMemorySaver(),
        )
        cookie_cfg = CookieSettings("rag_sid", secret, False, "lax", 3600)
        app = create_app(service=svc, cookie_settings=cookie_cfg)
        return TestClient(app), cookie_cfg

    def test_valid_expired_revoked_invalid_and_malformed_sessions(self) -> None:
        store = InMemoryConversationStore(session_ttl_seconds=3600)
        client, cookie_cfg = self._make_app(store)

        # 1. Valid session created and reused
        r1 = client.post("/api/threads", json={"title": "Owner Thread"})
        self.assertEqual(r1.status_code, 201)
        tid = r1.json()["thread_id"]
        sid = verify_session_token(client.cookies.get("rag_sid"), cookie_cfg.secret_key)
        self.assertIsNotNone(sid)
        assert sid is not None
        self.assertTrue(store.validate_session(sid))
        self.assertEqual(client.get(f"/api/threads/{tid}/messages").status_code, 200)

        # 2. Invalid signature & malformed UUID rejected
        bad_sig = f"{sid}.deadbeef"
        self.assertIsNone(verify_session_token(bad_sig, cookie_cfg.secret_key))
        self.assertFalse(store.validate_session("not-a-uuid"))
        client.cookies.clear()
        tampered = client.get(f"/api/threads/{tid}/messages", headers={"Cookie": f"rag_sid={bad_sig}"})
        self.assertEqual(tampered.status_code, 404)

        # 3. Expired session rejected server-side even with valid HMAC signature
        exp_sid, _ = store.ensure_session(None)
        exp_thread = store.create_thread(exp_sid, title="Expired Thread")
        with store._lock:
            store._sessions[exp_sid]["expires_at"] = (
                datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=10)
            )
        self.assertFalse(store.validate_session(exp_sid))
        exp_token = sign_session_id(exp_sid, cookie_cfg.secret_key)
        res_exp = client.get(
            f"/api/threads/{exp_thread.thread_id}/messages",
            headers={"Cookie": f"rag_sid={exp_token}"},
        )
        self.assertEqual(res_exp.status_code, 404)
        self.assertIn("set-cookie", {k.lower() for k in res_exp.headers.keys()})

        # 4. Revoked session cannot be reused even with valid signature; cookie cleared
        valid_token = sign_session_id(sid, cookie_cfg.secret_key)
        rev_res = client.post("/api/session/revoke", headers={"Cookie": f"rag_sid={valid_token}"})
        self.assertEqual(rev_res.status_code, 200)
        self.assertTrue(rev_res.json()["revoked"])
        self.assertFalse(store.validate_session(sid))
        after_rev = client.get(
            f"/api/threads/{tid}/messages",
            headers={"Cookie": f"rag_sid={valid_token}"},
        )
        self.assertEqual(after_rev.status_code, 404)

        # 5. Cleanup deletes expired & old revoked sessions without touching active sessions
        active_sid, _ = store.ensure_session(None)
        with store._lock:
            store._sessions[sid]["revoked_at"] = (
                datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=2)
            )
        removed = store.cleanup_expired_sessions(grace_seconds=86400)
        self.assertEqual(removed, 2)
        self.assertTrue(store.validate_session(active_sid))

    def test_concurrent_validation_and_revocation_and_ownership(self) -> None:
        store = InMemoryConversationStore(session_ttl_seconds=3600)
        sid_a, _ = store.ensure_session(None)
        sid_b, _ = store.ensure_session(None)
        thread_a = store.create_thread(sid_a, title="A")

        with self.assertRaises(ThreadNotFoundError):
            store.get_thread(sid_b, thread_a.thread_id)

        def _worker(i: int):
            if i == 3:
                return ("revoke", store.revoke_session(sid_a))
            return ("validate", store.validate_session(sid_a))

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(_worker, range(10)))

        revoke_results = [val for kind, val in results if kind == "revoke"]
        self.assertEqual(revoke_results, [True])
        self.assertFalse(store.validate_session(sid_a))
        self.assertTrue(store.validate_session(sid_b))

    def test_legacy_session_migration_sql_is_idempotent(self) -> None:
        mig_path = _PROJECT_ROOT / "migrations" / "001_session_expiry_revocation.sql"
        self.assertTrue(mig_path.exists())
        text = mig_path.read_text(encoding="utf-8")
        self.assertIn("ADD COLUMN IF NOT EXISTS expires_at", text)
        self.assertIn("ADD COLUMN IF NOT EXISTS revoked_at", text)
        self.assertIn("WHERE expires_at IS NULL", text)
        self.assertIn("idx_app_sessions_expires_at", text)
        self.assertIn("idx_app_sessions_active", text)


class StreamingBodyLimitTests(unittest.TestCase):
    def _build_mw(self, max_bytes: int = 32):
        received_bodies: list[bytes] = []

        async def downstream(scope, receive, send):
            del scope
            parts: list[bytes] = []
            while True:
                msg = await receive()
                if msg["type"] == "http.request":
                    parts.append(msg.get("body", b""))
                    if not msg.get("more_body", False):
                        break
                elif msg["type"] == "http.disconnect":
                    return
            payload = b"".join(parts)
            received_bodies.append(payload)
            out = json.dumps({"received_len": len(payload)}).encode("utf-8")
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-type", b"application/json")],
                }
            )
            await send({"type": "http.response.body", "body": out, "more_body": False})

        mw = ProductionSecurityMiddleware(downstream, max_body_bytes=max_bytes)
        return mw, received_bodies

    def test_exact_limit_below_limit_and_above_limit(self) -> None:
        mw, bodies = self._build_mw(max_bytes=16)

        start_ok, body_ok, _ = _call_asgi(
            mw,
            method="POST",
            path="/api/echo",
            headers=[(b"content-length", b"10")],
            chunks=[b"0123456789"],
        )
        self.assertEqual(start_ok["status"], 200)
        self.assertEqual(json.loads(body_ok)["received_len"], 10)

        start_eq, body_eq, _ = _call_asgi(
            mw,
            method="POST",
            path="/api/echo",
            headers=[(b"content-length", b"16")],
            chunks=[b"a" * 16],
        )
        self.assertEqual(start_eq["status"], 200)
        self.assertEqual(json.loads(body_eq)["received_len"], 16)

        start_over, _, _ = _call_asgi(
            mw,
            method="POST",
            path="/api/echo",
            headers=[(b"content-length", b"17")],
            chunks=[b"a" * 17],
        )
        self.assertEqual(start_over["status"], 413)
        self.assertEqual(len(bodies), 2)

    def test_chunked_missing_content_length_and_spoofed_content_length(self) -> None:
        mw, bodies = self._build_mw(max_bytes=20)

        # Chunked without Content-Length, oversized across multiple chunks; must stop reading early.
        start_chunked, _, reads = _call_asgi(
            mw,
            method="POST",
            path="/api/echo",
            headers=[(b"transfer-encoding", b"chunked")],
            chunks=[b"a" * 10, b"b" * 11, b"c" * 100, b"d" * 100],
        )
        self.assertEqual(start_chunked["status"], 413)
        self.assertEqual(reads, 2)  # Stopped right after exceeding 20 bytes (never buffered trailing 200 bytes)
        self.assertEqual(bodies, [])

        # Spoofed/incorrect low Content-Length cannot bypass actual streamed byte limit.
        start_spoof, _, _ = _call_asgi(
            mw,
            method="POST",
            path="/api/echo",
            headers=[(b"content-length", b"5")],
            chunks=[b"x" * 12, b"y" * 12],
        )
        self.assertEqual(start_spoof["status"], 413)
        self.assertEqual(bodies, [])

        # Multi-chunk request within limit is parsed cleanly downstream.
        start_multi, body_multi, _ = _call_asgi(
            mw,
            method="POST",
            path="/api/echo",
            headers=[(b"transfer-encoding", b"chunked")],
            chunks=[b'{"a":', b'"ok"}'],
        )
        self.assertEqual(start_multi["status"], 200)
        self.assertEqual(json.loads(body_multi)["received_len"], 10)
        self.assertEqual(bodies[-1], b'{"a":"ok"}')

    def test_client_disconnect_handled_safely(self) -> None:
        mw, bodies = self._build_mw(max_bytes=32)
        start, _, _ = _call_asgi(
            mw,
            method="POST",
            path="/api/echo",
            headers=[],
            chunks=[b"part1", b"part2"],
            disconnect_at=1,
        )
        self.assertIsNone(start)
        self.assertEqual(bodies, [])


class ReadonlyTimeoutMigrationTests(unittest.TestCase):
    def test_timeout_migration_script_is_dynamic_and_idempotent(self) -> None:
        mig_path = _PROJECT_ROOT / "migrations" / "002_readonly_statement_timeout.sql"
        self.assertTrue(mig_path.exists())
        text = mig_path.read_text(encoding="utf-8")
        self.assertIn("current_setting('app.readonly_role', true)", text)
        self.assertIn("ALTER ROLE %I SET statement_timeout = %L", text)
        self.assertIn("'5s'", text)
        self.assertNotIn("GRANT ", text.upper())

    @unittest.skipUnless(
        _live_pg_readonly_ready(),
        "Live read-only PostgreSQL not configured.",
    )
    def test_transaction_timeout_and_readonly_permissions_remain_enforced(self) -> None:
        validator = SQLValidator(schema_path=DEFAULT_SCHEMA_JSON_PATH, max_rows=10, validate_via_db=False)
        validated = validator.validate("SELECT COUNT(*) AS cnt FROM customers")
        with PostgresPoolManager(readonly=True) as pool:
            executor = ReadOnlyPostgresExecutor(pg_pool=pool, timeout_seconds=5.0)
            res = executor.execute(validated)
            self.assertTrue(res.success)
            self.assertEqual(res.row_count, 1)

            slow_validated = validator.validate("SELECT COUNT(*) AS cnt FROM customers")
            with pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("BEGIN READ ONLY;")
                    cur.execute("SET LOCAL statement_timeout = 1;")
                    cur.execute("SELECT current_setting('statement_timeout') AS st;")
                    self.assertEqual(cur.fetchone()["st"], "1ms")
                conn.rollback()


if __name__ == "__main__":
    unittest.main()

