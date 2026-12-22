"""Centralized SQLite and PostgreSQL data type normalization and compatibility checks."""

from __future__ import annotations

import re

_PARAM_SUFFIX_RE = re.compile(r"\s*\([^)]*\)\s*$")
_MULTI_SPACE_RE = re.compile(r"\s+")

_CANONICAL_FAMILY_MAP: dict[str, str] = {
    # Integer family
    "INTEGER": "INTEGER",
    "INT": "INTEGER",
    "INT2": "INTEGER",
    "INT4": "INTEGER",
    "INT8": "INTEGER",
    "SMALLINT": "INTEGER",
    "BIGINT": "INTEGER",
    "TINYINT": "INTEGER",
    "MEDIUMINT": "INTEGER",
    "SERIAL": "INTEGER",
    "BIGSERIAL": "INTEGER",
    "SMALLSERIAL": "INTEGER",
    # Floating-point / fixed-point decimal family
    "REAL": "NUMERIC",
    "FLOAT": "NUMERIC",
    "FLOAT4": "NUMERIC",
    "FLOAT8": "NUMERIC",
    "DOUBLE": "NUMERIC",
    "DOUBLE PRECISION": "NUMERIC",
    "NUMERIC": "NUMERIC",
    "DECIMAL": "NUMERIC",
    # Text / string family
    "TEXT": "TEXT",
    "VARCHAR": "TEXT",
    "CHARACTER VARYING": "TEXT",
    "CHAR": "TEXT",
    "CHARACTER": "TEXT",
    "BPCHAR": "TEXT",
    "CLOB": "TEXT",
    "CITEXT": "TEXT",
    # Temporal family
    "TIMESTAMP": "DATETIME",
    "TIMESTAMPTZ": "DATETIME",
    "TIMESTAMP WITH TIME ZONE": "DATETIME",
    "TIMESTAMP WITHOUT TIME ZONE": "DATETIME",
    "DATETIME": "DATETIME",
    "DATE": "DATETIME",
    "TIME": "DATETIME",
    "TIME WITH TIME ZONE": "DATETIME",
    "TIME WITHOUT TIME ZONE": "DATETIME",
    # Boolean family
    "BOOLEAN": "BOOLEAN",
    "BOOL": "BOOLEAN",
    # Binary / JSON
    "BLOB": "BINARY",
    "BYTEA": "BINARY",
    "JSON": "JSON",
    "JSONB": "JSON",
    "UUID": "UUID",
}


def normalize_db_type(raw_type: str | None) -> str:
    """Normalize SQLite/PostgreSQL type strings (removing length/precision params) into a canonical family."""
    if not raw_type or not isinstance(raw_type, str):
        return ""
    cleaned = _MULTI_SPACE_RE.sub(" ", raw_type.strip().upper())
    without_params = _PARAM_SUFFIX_RE.sub("", cleaned).strip()
    return _CANONICAL_FAMILY_MAP.get(without_params, without_params)


def are_types_compatible(schema_type: str | None, graph_type: str | None) -> bool:
    """Return True when two column types match directly or represent legitimate SQLite<->PostgreSQL migrations.

    - Same canonical family is compatible (e.g. INTEGER <-> SMALLINT, REAL <-> NUMERIC(10, 2),
      TEXT <-> VARCHAR(255), TIMESTAMPTZ <-> TIMESTAMP WITH TIME ZONE).
    - SQLite stores ISO-8601 dates/timestamps in TEXT columns because it has no native DATETIME/TIMESTAMPTZ;
      therefore schema=DATETIME (PostgreSQL TIMESTAMPTZ/TIMESTAMP/DATE) with graph/YAML=TEXT is compatible.
    - All genuinely incompatible combinations (e.g. INTEGER vs TEXT, INTEGER vs NUMERIC,
      BOOLEAN vs TEXT, TEXT schema vs INTEGER/NUMERIC) return False.
    """
    norm_schema = normalize_db_type(schema_type)
    norm_graph = normalize_db_type(graph_type)
    if not norm_schema or not norm_graph:
        return False

    if norm_schema == norm_graph:
        return True

    # SQLite stores timestamps/dates as TEXT; PostgreSQL extracts them as temporal types.
    if norm_schema == "DATETIME" and norm_graph == "TEXT":
        return True

    return False

