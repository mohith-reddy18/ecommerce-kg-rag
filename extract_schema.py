"""Run automatic schema extraction, save JSON output, verify completeness, and print summary."""

import argparse
import json
from pathlib import Path
from typing import Any

from db.connection import DEFAULT_DB_PATH, get_connection
from db.pg_connection import get_pg_connection, load_postgres_config
from db.schema_extractor import (
    DEFAULT_SCHEMA_JSON_PATH,
    extract_database_schema,
    extract_postgres_schema,
    format_schema_summary,
    get_pg_table_names,
    get_table_names,
    save_schema_to_json,
)


def verify_extracted_schema(
    schema: dict[str, Any],
    json_path: Path,
    *,
    source: str = "postgres",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Verify that the extracted schema and JSON file match the live database."""
    assert json_path.exists(), f"JSON schema file was not created at {json_path}"

    with json_path.open("r", encoding="utf-8") as json_file:
        loaded_schema = json.load(json_file)

    assert loaded_schema == schema, "Saved JSON schema differs from in-memory schema dict."

    if source == "sqlite":
        conn = get_connection(db_path)
        try:
            live_tables = get_table_names(conn)
        finally:
            conn.close()
    else:
        cfg = load_postgres_config(readonly=False)
        pg_conn = get_pg_connection(readonly=False)
        try:
            live_tables = get_pg_table_names(pg_conn, schema_name=cfg.schema)
        finally:
            pg_conn.close()

    extracted_tables = list(loaded_schema["tables"].keys())
    assert loaded_schema["table_count"] == 15, (
        f"Expected 15 tables, extracted {loaded_schema['table_count']}"
    )
    assert extracted_tables == live_tables, (
        f"Extracted tables {extracted_tables} do not match live tables {live_tables}"
    )

    total_columns = 0
    total_fks = 0
    for table_name, table_data in loaded_schema["tables"].items():
        columns = table_data["columns"]
        assert len(columns) > 0, f"Table '{table_name}' has no extracted columns."
        assert len(table_data["primary_keys"]) > 0, (
            f"Table '{table_name}' has no extracted primary key."
        )
        total_columns += len(columns)

        column_names = {col["name"] for col in columns}
        for fk in table_data["foreign_keys"]:
            total_fks += 1
            assert fk["column"] in column_names, (
                f"FK column '{fk['column']}' missing from '{table_name}' columns."
            )
            ref_table = fk["referenced_table"]
            ref_col = fk["referenced_column"]
            assert ref_table in loaded_schema["tables"], (
                f"Referenced table '{ref_table}' missing from extracted schema."
            )
            ref_table_cols = {c["name"] for c in loaded_schema["tables"][ref_table]["columns"]}
            assert ref_col in ref_table_cols, (
                f"Referenced column '{ref_table}.{ref_col}' missing from extracted schema."
            )

    assert total_columns == 105, f"Expected 105 columns, found {total_columns}"
    assert total_fks == 20, f"Expected 20 foreign keys, found {total_fks}"

    print("VERIFICATION PASSED:")
    print(f"  - Source backend: {source}")
    print(f"  - JSON file saved at: {json_path}")
    print(f"  - Tables extracted: {loaded_schema['table_count']}")
    print(f"  - Total columns extracted: {total_columns}")
    print(f"  - Total foreign keys preserved: {total_fks}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract database schema to data/extracted_schema.json.")
    parser.add_argument(
        "--source",
        choices=("postgres", "sqlite"),
        default="postgres",
        help="Database backend to extract metadata from (default: postgres).",
    )
    args = parser.parse_args()

    if args.source == "sqlite":
        extracted = extract_database_schema(DEFAULT_DB_PATH)
    else:
        extracted = extract_postgres_schema()

    saved_path = save_schema_to_json(extracted, DEFAULT_SCHEMA_JSON_PATH)
    verify_extracted_schema(extracted, saved_path, source=args.source, db_path=DEFAULT_DB_PATH)
    print("\n" + format_schema_summary(extracted))
