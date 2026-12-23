"""Safe read-only verifier and opt-in admin applier for the NL2SQL role statement_timeout (5s)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from psycopg import sql

from db.pg_connection import PostgresPoolManager, load_postgres_config

DEFAULT_STATEMENT_TIMEOUT = "5s"


def verify_readonly_timeout(timeout_label: str = DEFAULT_STATEMENT_TIMEOUT) -> int:
    """Connect as the configured read-only role and report its effective default statement_timeout."""
    ro_cfg = load_postgres_config(readonly=True)
    with PostgresPoolManager(readonly=True, config=ro_cfg) as pool:
        with pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT current_user AS role_name, current_setting('statement_timeout') AS effective_timeout;")
                row = cur.fetchone()
            conn.rollback()

    role_name = row["role_name"] if row else ro_cfg.user
    effective = row["effective_timeout"] if row else "unknown"
    print(f"Read-only role: {role_name}")
    print(f"Effective default statement_timeout: {effective}")
    if str(effective).strip().lower() in (timeout_label.lower(), "5000ms"):
        print("STATUS: OK (5-second role-level default timeout active)")
        return 0
    print(
        f"STATUS: NEEDS_CONFIG (expected {timeout_label}; run with --apply using admin credentials "
        f"or execute: ALTER ROLE \"{role_name}\" SET statement_timeout = '{timeout_label}';)"
    )
    return 1


def apply_readonly_timeout(timeout_label: str = DEFAULT_STATEMENT_TIMEOUT) -> int:
    """Apply ALTER ROLE <configured_readonly_role> SET statement_timeout = '5s' using admin config."""
    ro_cfg = load_postgres_config(readonly=True)
    admin_cfg = load_postgres_config(readonly=False)
    if not ro_cfg.user:
        print("ERROR: Could not determine configured read-only role name.", file=sys.stderr)
        return 2

    with PostgresPoolManager(readonly=False, config=admin_cfg) as pool:
        with pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL("ALTER ROLE {} SET statement_timeout = %s;").format(
                        sql.Identifier(ro_cfg.user)
                    ),
                    (timeout_label,),
                )
            conn.commit()
    print(f"Applied statement_timeout = '{timeout_label}' to role '{ro_cfg.user}'.")
    return verify_readonly_timeout(timeout_label)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify (default) or apply (--apply) the 5s statement_timeout on the configured read-only role."
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply ALTER ROLE SET statement_timeout = '5s' using configured admin DB credentials.",
    )
    args = parser.parse_args()
    if args.apply:
        return apply_readonly_timeout(DEFAULT_STATEMENT_TIMEOUT)
    return verify_readonly_timeout(DEFAULT_STATEMENT_TIMEOUT)


if __name__ == "__main__":
    raise SystemExit(main())
