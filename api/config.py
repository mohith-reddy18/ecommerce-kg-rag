"""Environment-backed FastAPI configuration without hardcoded secrets."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from db.connection import PROJECT_ROOT
from db.schema_extractor import DEFAULT_SCHEMA_JSON_PATH
from embeddings.embedder import DEFAULT_EMBEDDING_MODEL
from embeddings.neo4j_vector_store import (
    DEFAULT_COLUMN_VECTOR_INDEX,
    DEFAULT_TABLE_VECTOR_INDEX,
)


@dataclass(frozen=True)
class AppSettings:
    """Runtime settings for the FastAPI RAG service."""

    cors_origins: list[str]
    pg_schema: str
    schema_path: Path
    neo4j_table_vector_index: str
    neo4j_column_vector_index: str
    embedding_model: str
    sql_max_rows: int
    sql_timeout_seconds: float
    retrieval_top_k: int
    retrieval_max_tables: int


def load_settings(env_path: Path | str | None = None) -> AppSettings:
    """Load non-secret service configuration from .env and environment variables."""
    target_env = Path(env_path) if env_path is not None else (PROJECT_ROOT / ".env")
    if target_env.exists():
        load_dotenv(target_env, override=False)

    raw_origins = os.environ.get(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
    )
    cors_origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]

    return AppSettings(
        cors_origins=cors_origins,
        pg_schema=(os.environ.get("POSTGRES_SCHEMA") or "public").strip() or "public",
        schema_path=Path(os.environ.get("SCHEMA_JSON_PATH", str(DEFAULT_SCHEMA_JSON_PATH))),
        neo4j_table_vector_index=os.environ.get(
            "NEO4J_TABLE_VECTOR_INDEX", DEFAULT_TABLE_VECTOR_INDEX
        ),
        neo4j_column_vector_index=os.environ.get(
            "NEO4J_COLUMN_VECTOR_INDEX", DEFAULT_COLUMN_VECTOR_INDEX
        ),
        embedding_model=os.environ.get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        sql_max_rows=max(1, int(os.environ.get("SQL_MAX_ROWS", "100"))),
        sql_timeout_seconds=max(0.5, float(os.environ.get("SQL_TIMEOUT_SECONDS", "5.0"))),
        retrieval_top_k=max(1, int(os.environ.get("RETRIEVAL_TOP_K", "8"))),
        retrieval_max_tables=max(1, int(os.environ.get("RETRIEVAL_MAX_TABLES", "9"))),
    )
