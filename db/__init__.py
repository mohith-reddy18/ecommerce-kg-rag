"""Database package for the E-commerce Knowledge Graph RAG project."""

from db.connection import DEFAULT_DB_PATH, get_connection
from db.pg_connection import (
    PostgresConfig,
    PostgresConfigError,
    PostgresConnectionError,
    PostgresPoolManager,
    get_pg_connection,
    load_postgres_config,
)
from db.pg_schema import BUSINESS_TABLES_ORDER, create_pg_tables, ensure_readonly_role
from db.schema import create_tables, drop_all_tables
from db.schema_extractor import (
    DEFAULT_SCHEMA_JSON_PATH,
    extract_database_schema,
    extract_postgres_schema,
    format_schema_summary,
    save_schema_to_json,
)
from db.seed import seed_database
from db.type_compatibility import are_types_compatible, normalize_db_type

__all__ = [
    "BUSINESS_TABLES_ORDER",
    "DEFAULT_DB_PATH",
    "DEFAULT_SCHEMA_JSON_PATH",
    "PostgresConfig",
    "PostgresConfigError",
    "PostgresConnectionError",
    "PostgresPoolManager",
    "get_connection",
    "get_pg_connection",
    "load_postgres_config",
    "create_pg_tables",
    "ensure_readonly_role",
    "create_tables",
    "drop_all_tables",
    "seed_database",
    "extract_database_schema",
    "extract_postgres_schema",
    "save_schema_to_json",
    "format_schema_summary",
    "are_types_compatible",
    "normalize_db_type",
]

