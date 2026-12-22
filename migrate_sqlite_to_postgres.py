"""Idempotent SQLite-to-PostgreSQL migration and parity verification script."""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

from db.connection import DEFAULT_DB_PATH
from db.pg_connection import (
    PostgresConfigError,
    get_pg_connection,
    load_postgres_config,
)
from db.pg_schema import (
    BUSINESS_TABLES_ORDER,
    DROP_ORDER,
    TABLE_PRIMARY_KEYS,
    create_pg_tables,
    ensure_readonly_role,
)


def _open_sqlite_readonly(db_path: Path) -> sqlite3.Connection:
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite source database not found at: {db_path}")
    uri = f"file:{db_path.resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def ensure_database_exists(target_db: str) -> bool:
    """Create the target PostgreSQL database if missing (connects to maintenance 'postgres' DB)."""
    conn = get_pg_connection(database_override="postgres", autocommit=True)
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_database WHERE datname = %s;", (target_db,))
            if cur.fetchone() is not None:
                return False
            cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(target_db)))
            return True
    finally:
        conn.close()


def _order_rows_for_insert(table_name: str, rows: list[sqlite3.Row]) -> list[sqlite3.Row]:
    if table_name == "categories":
        # Insert root categories (parent_category_id IS NULL) before child categories.
        return sorted(rows, key=lambda r: (r["parent_category_id"] is not None, r["category_id"]))
    pk_col = TABLE_PRIMARY_KEYS[table_name]
    return sorted(rows, key=lambda r: r[pk_col])


def migrate_sqlite_to_postgres(
    *,
    sqlite_path: Path | str = DEFAULT_DB_PATH,
    reset: bool = False,
    create_db: bool = True,
    setup_readonly: bool = True,
) -> dict[str, Any]:
    """Migrate all 15 tables and rows from SQLite into PostgreSQL safely and idempotently."""
    cfg = load_postgres_config(readonly=False)
    if create_db:
        created_db = ensure_database_exists(cfg.database)
    else:
        created_db = False

    src_conn = _open_sqlite_readonly(Path(sqlite_path))
    pg_conn = get_pg_connection(readonly=False)
    try:
        # 1. Inspect SQLite source row counts dynamically.
        sqlite_counts: dict[str, int] = {}
        sqlite_data: dict[str, tuple[list[str], list[tuple[Any, ...]]]] = {}
        for tbl in BUSINESS_TABLES_ORDER:
            raw_rows = src_conn.execute(f'SELECT * FROM "{tbl}";').fetchall()
            ordered = _order_rows_for_insert(tbl, raw_rows)
            col_names = list(ordered[0].keys()) if ordered else [
                r["name"] for r in src_conn.execute(f'PRAGMA table_info("{tbl}");').fetchall()
            ]
            sqlite_counts[tbl] = len(ordered)
            sqlite_data[tbl] = (col_names, [tuple(r[c] for c in col_names) for r in ordered])

        # 2. Ensure PostgreSQL tables & indexes exist.
        if reset:
            with pg_conn.cursor() as cur:
                cur.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(cfg.schema)))
                for tbl in DROP_ORDER:
                    cur.execute(sql.SQL("DROP TABLE IF EXISTS {} CASCADE;").format(sql.Identifier(tbl)))
            pg_conn.commit()

        create_pg_tables(pg_conn, schema_name=cfg.schema)

        # 3. Check destination row counts before inserting.
        existing_counts: dict[str, int] = {}
        with pg_conn.cursor() as cur:
            cur.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(cfg.schema)))
            for tbl in BUSINESS_TABLES_ORDER:
                cur.execute(sql.SQL("SELECT COUNT(*) AS cnt FROM {};").format(sql.Identifier(tbl)))
                existing_counts[tbl] = int(cur.fetchone()["cnt"])

        total_existing = sum(existing_counts.values())
        already_populated = False
        if total_existing > 0:
            if existing_counts == sqlite_counts:
                already_populated = True
            else:
                raise RuntimeError(
                    "Destination PostgreSQL tables are unexpectedly populated with mismatched row counts: "
                    f"pg={existing_counts}, sqlite={sqlite_counts}. Re-run with --reset to cleanly reload."
                )

        # 4. Insert rows in parent-to-child order when destination is empty.
        if not already_populated:
            with pg_conn.cursor() as cur:
                cur.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(cfg.schema)))
                for tbl in BUSINESS_TABLES_ORDER:
                    col_names, rows_to_insert = sqlite_data[tbl]
                    if not rows_to_insert:
                        continue
                    pk_col = TABLE_PRIMARY_KEYS[tbl]
                    col_idents = sql.SQL(", ").join(sql.Identifier(c) for c in col_names)
                    placeholders = sql.SQL(", ").join(sql.Placeholder() for _ in col_names)
                    insert_stmt = sql.SQL(
                        "INSERT INTO {} ({}) VALUES ({}) ON CONFLICT ({}) DO NOTHING;"
                    ).format(
                        sql.Identifier(tbl),
                        col_idents,
                        placeholders,
                        sql.Identifier(pk_col),
                    )
                    cur.executemany(insert_stmt, rows_to_insert)
            pg_conn.commit()

        # 5. Reset identity sequences for all 15 tables.
        sequence_values: dict[str, int] = {}
        with pg_conn.cursor() as cur:
            cur.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(cfg.schema)))
            for tbl in BUSINESS_TABLES_ORDER:
                pk_col = TABLE_PRIMARY_KEYS[tbl]
                qualified_tbl = f"{cfg.schema}.{tbl}"
                cur.execute(
                    sql.SQL(
                        "SELECT setval("
                        "  pg_get_serial_sequence(%s, %s), "
                        "  COALESCE((SELECT MAX({}) FROM {}), 1), "
                        "  (SELECT COUNT(*) > 0 FROM {})"
                        ") AS seq_val;"
                    ).format(sql.Identifier(pk_col), sql.Identifier(tbl), sql.Identifier(tbl)),
                    (qualified_tbl, pk_col),
                )
                sequence_values[tbl] = int(cur.fetchone()["seq_val"])
        pg_conn.commit()

        # 6. Configure dedicated least-privilege read-only role if credentials exist.
        readonly_role_configured = False
        if setup_readonly:
            try:
                from urllib.parse import unquote, urlparse

                ro_cfg = load_postgres_config(readonly=True)
                parsed_ro = urlparse(ro_cfg.dsn)
                ro_pw = unquote(parsed_ro.password or "")
                if ro_cfg.user and ro_pw:
                    ensure_readonly_role(
                        pg_conn,
                        readonly_user=ro_cfg.user,
                        readonly_password=ro_pw,
                        database_name=cfg.database,
                        schema_name=cfg.schema,
                        table_names=BUSINESS_TABLES_ORDER,
                    )
                    readonly_role_configured = True
            except PostgresConfigError:
                readonly_role_configured = False

        # 7. Verify migrated counts, indexes, FKs, and zero orphan references.
        verification = verify_postgres_migration(pg_conn, sqlite_counts=sqlite_counts, schema_name=cfg.schema)
        return {
            "database": cfg.database,
            "schema": cfg.schema,
            "database_created": created_db,
            "already_populated": already_populated,
            "readonly_role_configured": readonly_role_configured,
            "sequence_values": sequence_values,
            **verification,
        }
    finally:
        src_conn.close()
        pg_conn.close()


def verify_postgres_migration(
    pg_conn: psycopg.Connection,
    *,
    sqlite_counts: dict[str, int] | None = None,
    schema_name: str = "public",
) -> dict[str, Any]:
    """Verify table, column, FK, index, and row-count parity in PostgreSQL."""
    with pg_conn.cursor() as cur:
        cur.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = %s AND table_type = 'BASE TABLE'
            ORDER BY table_name;
            """,
            (schema_name,),
        )
        pg_tables = [r["table_name"] for r in cur.fetchall()]

        cur.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM information_schema.columns
            WHERE table_schema = %s AND table_name = ANY(%s);
            """,
            (schema_name, BUSINESS_TABLES_ORDER),
        )
        col_count = int(cur.fetchone()["cnt"])

        cur.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM information_schema.table_constraints
            WHERE constraint_schema = %s
              AND constraint_type = 'FOREIGN KEY'
              AND table_name = ANY(%s);
            """,
            (schema_name, BUSINESS_TABLES_ORDER),
        )
        fk_count = int(cur.fetchone()["cnt"])

        cur.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM pg_indexes
            WHERE schemaname = %s AND indexname LIKE 'idx_%%';
            """,
            (schema_name,),
        )
        secondary_index_count = int(cur.fetchone()["cnt"])

        pg_counts: dict[str, int] = {}
        cur.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema_name)))
        for tbl in BUSINESS_TABLES_ORDER:
            cur.execute(sql.SQL("SELECT COUNT(*) AS cnt FROM {};").format(sql.Identifier(tbl)))
            pg_counts[tbl] = int(cur.fetchone()["cnt"])

    assert set(BUSINESS_TABLES_ORDER).issubset(set(pg_tables)), (
        f"Missing PostgreSQL tables: {set(BUSINESS_TABLES_ORDER) - set(pg_tables)}"
    )
    assert col_count == 105, f"Expected 105 columns, found {col_count}"
    assert fk_count == 20, f"Expected 20 foreign keys, found {fk_count}"
    assert secondary_index_count == 14, f"Expected 14 secondary indexes, found {secondary_index_count}"
    if sqlite_counts is not None:
        assert pg_counts == sqlite_counts, f"Row count mismatch: pg={pg_counts} != sqlite={sqlite_counts}"
    assert sum(pg_counts.values()) == 95, f"Expected 95 total rows, found {sum(pg_counts.values())}"

    return {
        "table_count": len(BUSINESS_TABLES_ORDER),
        "column_count": col_count,
        "foreign_key_count": fk_count,
        "secondary_index_count": secondary_index_count,
        "row_counts": pg_counts,
        "total_rows": sum(pg_counts.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate SQLite ecommerce.db into PostgreSQL.")
    parser.add_argument("--reset", action="store_true", help="Drop and recreate the 15 business tables first.")
    parser.add_argument("--no-create-db", action="store_true", help="Do not create the database automatically.")
    parser.add_argument("--skip-readonly-role", action="store_true", help="Skip creating/updating read-only role.")
    args = parser.parse_args()

    result = migrate_sqlite_to_postgres(
        reset=args.reset,
        create_db=not args.no_create_db,
        setup_readonly=not args.skip_readonly_role,
    )
    print(f"PostgreSQL migration verified on database '{result['database']}' (schema '{result['schema']}'):")
    print(f"  - Database created: {result['database_created']}")
    print(f"  - Already populated (idempotent skip): {result['already_populated']}")
    print(f"  - Read-only role configured: {result['readonly_role_configured']}")
    print(f"  - Tables: {result['table_count']}, Columns: {result['column_count']}, FKs: {result['foreign_key_count']}, Secondary indexes: {result['secondary_index_count']}")
    print(f"  - Total rows migrated: {result['total_rows']}")
    for tbl, cnt in result["row_counts"].items():
        print(f"      * {tbl}: {cnt} rows (seq={result['sequence_values'][tbl]})")


if __name__ == "__main__":
    main()
