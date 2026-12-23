-- Idempotent migration: set a 5-second default statement_timeout on the configured read-only NL2SQL role.
-- Does NOT alter privileges or the main application role.
--
-- Usage (replace <readonly_role_name> with your actual configured role name from READONLY_DATABASE_URL / POSTGRES_READONLY_USER):
--   psql "$ADMIN_DATABASE_URL" -v readonly_role='<readonly_role_name>' -f migrations/002_readonly_statement_timeout.sql
--
-- Or directly in a SQL console:
--   SET LOCAL app.readonly_role = '<readonly_role_name>';
--   \i migrations/002_readonly_statement_timeout.sql

DO $$
DECLARE
    target_role TEXT := NULLIF(BTRIM(current_setting('app.readonly_role', true)), '');
BEGIN
    IF target_role IS NULL THEN
        RAISE EXCEPTION 'Missing app.readonly_role setting. Run: SET LOCAL app.readonly_role = ''<your_readonly_role>''; before executing this block.';
    END IF;

    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = target_role) THEN
        RAISE EXCEPTION 'Configured read-only role does not exist.';
    END IF;

    EXECUTE format('ALTER ROLE %I SET statement_timeout = %L', target_role, '5s');
END $$;

