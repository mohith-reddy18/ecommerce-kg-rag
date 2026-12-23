-- Idempotent migration: add server-side session expiration & revocation to app.app_sessions.
-- Safe to run on existing databases with legacy sessions (backfills expires_at from last_seen_at + 30 days).

CREATE SCHEMA IF NOT EXISTS app;

ALTER TABLE app.app_sessions
    ADD COLUMN IF NOT EXISTS expires_at TIMESTAMPTZ
        NOT NULL DEFAULT (CURRENT_TIMESTAMP + INTERVAL '30 days');

ALTER TABLE app.app_sessions
    ADD COLUMN IF NOT EXISTS revoked_at TIMESTAMPTZ NULL;

UPDATE app.app_sessions
SET expires_at = COALESCE(last_seen_at, created_at, CURRENT_TIMESTAMP) + INTERVAL '30 days'
WHERE expires_at IS NULL;

CREATE INDEX IF NOT EXISTS idx_app_sessions_expires_at
    ON app.app_sessions (expires_at);

CREATE INDEX IF NOT EXISTS idx_app_sessions_active
    ON app.app_sessions (session_id)
    WHERE revoked_at IS NULL;

