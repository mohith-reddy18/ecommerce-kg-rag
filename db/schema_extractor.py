"""Automatic database schema extraction for PostgreSQL (and SQLite backup source)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import psycopg

from db.connection import DEFAULT_DB_PATH, PROJECT_ROOT, get_connection
from db.pg_connection import PostgresConfig, get_pg_connection, load_postgres_config

DEFAULT_SCHEMA_JSON_PATH = PROJECT_ROOT / "data" / "extracted_schema.json"

# Reserved prefixes/names for future session, conversation, and checkpoint tables.
PRIVATE_APP_TABLE_PREFIXES: tuple[str, ...] = ("app_", "chat_", "checkpoint")


def _is_private_table(table_name: str) -> bool:
    lower = table_name.lower()
    return lower.startswith(PRIVATE_APP_TABLE_PREFIXES)


# ---------------------------------------------------------------------------
# PostgreSQL metadata extraction (information_schema)
# ---------------------------------------------------------------------------


def get_pg_table_names(
    conn: psycopg.Connection,
    schema_name: str = "public",
    *,
    include_private: bool = False,
) -> list[str]:
    """Retrieve user-defined table names dynamically from information_schema.tables."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = %s
              AND table_type = 'BASE TABLE'
            ORDER BY table_name;
            """,
            (schema_name,),
        )
        rows = cur.fetchall()
    names = [str(row["table_name"]) for row in rows]
    if not include_private:
        names = [n for n in names if not _is_private_table(n)]
    return names


def extract_pg_table_columns(
    conn: psycopg.Connection,
    table_name: str,
    schema_name: str = "public",
) -> list[dict[str, Any]]:
    """Extract column metadata and primary-key flags using information_schema."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                c.ordinal_position,
                c.column_name,
                c.data_type,
                c.udt_name,
                c.is_nullable,
                c.column_default,
                pk_kcu.ordinal_position AS pk_position
            FROM information_schema.columns AS c
            LEFT JOIN (
                SELECT
                    kcu.table_schema,
                    kcu.table_name,
                    kcu.column_name,
                    kcu.ordinal_position
                FROM information_schema.table_constraints AS tc
                JOIN information_schema.key_column_usage AS kcu
                  ON tc.constraint_schema = kcu.constraint_schema
                 AND tc.constraint_name = kcu.constraint_name
                 AND tc.table_name = kcu.table_name
                WHERE tc.constraint_type = 'PRIMARY KEY'
                  AND tc.table_schema = %s
                  AND tc.table_name = %s
            ) AS pk_kcu
              ON c.table_schema = pk_kcu.table_schema
             AND c.table_name = pk_kcu.table_name
             AND c.column_name = pk_kcu.column_name
            WHERE c.table_schema = %s
              AND c.table_name = %s
            ORDER BY c.ordinal_position;
            """,
            (schema_name, table_name, schema_name, table_name),
        )
        rows = cur.fetchall()

    columns: list[dict[str, Any]] = []
    for row in rows:
        pk_pos = row["pk_position"]
        is_pk = pk_pos is not None
        data_type = str(row["data_type"] or "text").upper()
        if data_type == "USER-DEFINED" and row.get("udt_name"):
            data_type = str(row["udt_name"]).upper()
        columns.append(
            {
                "cid": int(row["ordinal_position"]) - 1,
                "name": str(row["column_name"]),
                "type": data_type,
                "not_null": str(row["is_nullable"]).upper() == "NO",
                "default_value": row["column_default"],
                "is_primary_key": is_pk,
                "primary_key_position": int(pk_pos) if is_pk else None,
            }
        )
    return columns


def extract_pg_table_foreign_keys(
    conn: psycopg.Connection,
    table_name: str,
    schema_name: str = "public",
) -> list[dict[str, Any]]:
    """Extract foreign-key metadata using information_schema tables and key_column_usage."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                tc.constraint_name,
                kcu.ordinal_position AS seq,
                kcu.column_name AS column_name,
                ref_kcu.table_name AS referenced_table,
                ref_kcu.column_name AS referenced_column,
                rc.update_rule AS on_update,
                rc.delete_rule AS on_delete,
                rc.match_option AS match_option
            FROM information_schema.table_constraints AS tc
            JOIN information_schema.key_column_usage AS kcu
              ON tc.constraint_schema = kcu.constraint_schema
             AND tc.constraint_name = kcu.constraint_name
             AND tc.table_name = kcu.table_name
            JOIN information_schema.referential_constraints AS rc
              ON tc.constraint_schema = rc.constraint_schema
             AND tc.constraint_name = rc.constraint_name
            JOIN information_schema.key_column_usage AS ref_kcu
              ON rc.unique_constraint_schema = ref_kcu.constraint_schema
             AND rc.unique_constraint_name = ref_kcu.constraint_name
             AND COALESCE(kcu.position_in_unique_constraint, kcu.ordinal_position) = ref_kcu.ordinal_position
            WHERE tc.constraint_type = 'FOREIGN KEY'
              AND tc.table_schema = %s
              AND tc.table_name = %s
            ORDER BY tc.constraint_name, kcu.ordinal_position;
            """,
            (schema_name, table_name),
        )
        rows = cur.fetchall()

    foreign_keys: list[dict[str, Any]] = []
    constraint_ids: dict[str, int] = {}
    for row in rows:
        cname = str(row["constraint_name"])
        if cname not in constraint_ids:
            constraint_ids[cname] = len(constraint_ids)
        foreign_keys.append(
            {
                "id": constraint_ids[cname],
                "seq": max(0, int(row["seq"]) - 1),
                "column": str(row["column_name"]),
                "referenced_table": str(row["referenced_table"]),
                "referenced_column": str(row["referenced_column"]),
                "on_update": str(row["on_update"] or "NO ACTION"),
                "on_delete": str(row["on_delete"] or "NO ACTION"),
                "match": str(row["match_option"] or "NONE"),
            }
        )
    return foreign_keys


def extract_postgres_schema(
    *,
    conn: psycopg.Connection | None = None,
    config: PostgresConfig | None = None,
    schema_name: str | None = None,
    readonly: bool = False,
) -> dict[str, Any]:
    """Connect to PostgreSQL and dynamically extract the business database schema."""
    owns_conn = conn is None
    resolved_cfg = config or load_postgres_config(readonly=readonly)
    target_schema = schema_name or resolved_cfg.schema

    active_conn = conn or get_pg_connection(readonly=readonly)
    try:
        table_names = get_pg_table_names(active_conn, schema_name=target_schema)
        tables: dict[str, dict[str, Any]] = {}

        for table_name in table_names:
            columns = extract_pg_table_columns(active_conn, table_name, schema_name=target_schema)
            foreign_keys = extract_pg_table_foreign_keys(
                active_conn, table_name, schema_name=target_schema
            )
            primary_keys = [
                col["name"]
                for col in sorted(
                    (c for c in columns if c["is_primary_key"]),
                    key=lambda c: c["primary_key_position"] or 0,
                )
            ]

            tables[table_name] = {
                "primary_keys": primary_keys,
                "columns": columns,
                "foreign_keys": foreign_keys,
            }

        sanitized_location = (
            f"postgresql://{resolved_cfg.host}:{resolved_cfg.port}/{resolved_cfg.database}"
            f"?schema={target_schema}"
        )
        return {
            "database_path": sanitized_location,
            "database_backend": "postgresql",
            "table_count": len(tables),
            "tables": tables,
        }
    finally:
        if owns_conn:
            active_conn.close()


# ---------------------------------------------------------------------------
# Legacy SQLite extraction helpers (retained for migration parity checks)
# ---------------------------------------------------------------------------


def _quote_identifier(identifier: str) -> str:
    """Safely double-quote a SQLite identifier for PRAGMA statements."""
    escaped = identifier.replace('"', '""')
    return f'"{escaped}"'


def get_table_names(conn: sqlite3.Connection) -> list[str]:
    """Retrieve all user-defined table names from sqlite_master."""
    rows = conn.execute(
        """
        SELECT name
        FROM sqlite_master
        WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
        ORDER BY name;
        """
    ).fetchall()
    return [row["name"] for row in rows]


def extract_table_columns(conn: sqlite3.Connection, table_name: str) -> list[dict[str, Any]]:
    """Extract column metadata for a SQLite table using PRAGMA table_info."""
    quoted_table = _quote_identifier(table_name)
    rows = conn.execute(f"PRAGMA table_info({quoted_table});").fetchall()

    columns: list[dict[str, Any]] = []
    for row in rows:
        pk_position = int(row["pk"])
        columns.append(
            {
                "cid": int(row["cid"]),
                "name": row["name"],
                "type": row["type"] or "ANY",
                "not_null": bool(row["notnull"]),
                "default_value": row["dflt_value"],
                "is_primary_key": pk_position > 0,
                "primary_key_position": pk_position if pk_position > 0 else None,
            }
        )
    return columns


def extract_table_foreign_keys(conn: sqlite3.Connection, table_name: str) -> list[dict[str, Any]]:
    """Extract foreign-key relationships for a SQLite table using PRAGMA foreign_key_list."""
    quoted_table = _quote_identifier(table_name)
    rows = conn.execute(f"PRAGMA foreign_key_list({quoted_table});").fetchall()

    foreign_keys: list[dict[str, Any]] = []
    for row in rows:
        foreign_keys.append(
            {
                "id": int(row["id"]),
                "seq": int(row["seq"]),
                "column": row["from"],
                "referenced_table": row["table"],
                "referenced_column": row["to"],
                "on_update": row["on_update"],
                "on_delete": row["on_delete"],
                "match": row["match"],
            }
        )
    return foreign_keys


def extract_database_schema(db_path: Path | str | None = None) -> dict[str, Any]:
    """Extract the full schema from PostgreSQL by default, or SQLite if a file path is passed."""
    if db_path is not None:
        path = Path(db_path)
        if not path.exists():
            raise FileNotFoundError(f"SQLite database not found at: {path}")

        conn = get_connection(path)
        try:
            table_names = get_table_names(conn)
            tables: dict[str, dict[str, Any]] = {}

            for table_name in table_names:
                columns = extract_table_columns(conn, table_name)
                foreign_keys = extract_table_foreign_keys(conn, table_name)
                primary_keys = [
                    col["name"]
                    for col in sorted(
                        (c for c in columns if c["is_primary_key"]),
                        key=lambda c: c["primary_key_position"] or 0,
                    )
                ]

                tables[table_name] = {
                    "primary_keys": primary_keys,
                    "columns": columns,
                    "foreign_keys": foreign_keys,
                }

            return {
                "database_path": str(path),
                "database_backend": "sqlite",
                "table_count": len(tables),
                "tables": tables,
            }
        finally:
            conn.close()

    return extract_postgres_schema()


def save_schema_to_json(
    schema: dict[str, Any],
    output_path: Path | str = DEFAULT_SCHEMA_JSON_PATH,
) -> Path:
    """Write the extracted schema dictionary to a formatted JSON file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as json_file:
        json.dump(schema, json_file, indent=2)
    return path


def format_schema_summary(schema: dict[str, Any]) -> str:
    """Build a readable plain-text summary of the extracted database schema."""
    lines: list[str] = [
        f"Database: {schema['database_path']}",
        f"Total Tables Extracted: {schema['table_count']}",
        "=" * 72,
    ]

    for index, (table_name, table_info) in enumerate(schema["tables"].items(), start=1):
        pk_text = ", ".join(table_info["primary_keys"]) if table_info["primary_keys"] else "None"
        lines.append(f"\n[{index}] Table: {table_name} (Primary Key: {pk_text})")
        lines.append("  Columns:")

        for col in table_info["columns"]:
            flags: list[str] = []
            if col["is_primary_key"]:
                flags.append("PK")
            if col["not_null"]:
                flags.append("NOT NULL")
            if col["default_value"] is not None:
                flags.append(f"DEFAULT {col['default_value']}")
            flags_str = f" [{', '.join(flags)}]" if flags else ""
            lines.append(f"    - {col['name']} ({col['type']}){flags_str}")

        lines.append("  Foreign Keys:")
        if table_info["foreign_keys"]:
            for fk in table_info["foreign_keys"]:
                lines.append(
                    f"    - {fk['column']} -> {fk['referenced_table']}.{fk['referenced_column']} "
                    f"(ON UPDATE {fk['on_update']}, ON DELETE {fk['on_delete']})"
                )
        else:
            lines.append("    - None")

    return "\n".join(lines)
