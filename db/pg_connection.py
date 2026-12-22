"""Environment-backed PostgreSQL connection and pooling helpers (admin vs read-only)."""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
from urllib.parse import quote_plus, urlparse

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from db.connection import PROJECT_ROOT


class PostgresConfigError(ValueError):
    """Raised when required PostgreSQL configuration is missing or invalid."""


class PostgresConnectionError(RuntimeError):
    """Raised when PostgreSQL cannot be reached."""


@dataclass(frozen=True)
class PostgresConfig:
    """PostgreSQL connection settings loaded from environment variables."""

    dsn: str
    host: str
    port: int
    database: str
    user: str
    schema: str = "public"
    sslmode: str = "prefer"

    def sanitized_target(self) -> str:
        """Return non-secret connection description safe for logs and health checks."""
        return f"{self.host}:{self.port}/{self.database} (schema={self.schema}, user={self.user})"


def _load_env(env_path: Path | str | None = None) -> None:
    target = Path(env_path) if env_path is not None else (PROJECT_ROOT / ".env")
    if target.exists():
        load_dotenv(target, override=False)


def _parse_dsn_metadata(dsn: str, schema: str, sslmode: str) -> PostgresConfig:
    parsed = urlparse(dsn)
    if parsed.scheme not in {"postgresql", "postgres"}:
        raise PostgresConfigError("PostgreSQL DSN must use postgresql:// or postgres:// scheme.")
    host = parsed.hostname or "localhost"
    port = parsed.port or 5432
    database = (parsed.path or "").lstrip("/") or "ecommerce_rag"
    user = parsed.username or ""
    return PostgresConfig(
        dsn=dsn,
        host=host,
        port=port,
        database=database,
        user=user,
        schema=schema,
        sslmode=sslmode,
    )


def _build_dsn(
    *,
    host: str,
    port: int,
    database: str,
    user: str,
    password: str,
    sslmode: str,
) -> str:
    encoded_user = quote_plus(user)
    encoded_pw = quote_plus(password)
    encoded_db = quote_plus(database)
    base = f"postgresql://{encoded_user}:{encoded_pw}@{host}:{port}/{encoded_db}"
    if sslmode:
        return f"{base}?sslmode={quote_plus(sslmode)}"
    return base


def _is_placeholder(val: str) -> bool:
    lowered = val.strip().lower()
    return not lowered or "your_" in lowered or lowered in {"changeme", "placeholder"}


def load_postgres_config(
    *,
    readonly: bool = False,
    env_path: Path | str | None = None,
    database_override: str | None = None,
) -> PostgresConfig:
    """Load PostgreSQL admin/app or least-privilege read-only config from env vars."""
    _load_env(env_path)

    schema = (os.environ.get("POSTGRES_SCHEMA") or "public").strip() or "public"
    sslmode = (os.environ.get("POSTGRES_SSLMODE") or "prefer").strip()

    if readonly:
        ro_url = (os.environ.get("READONLY_DATABASE_URL") or os.environ.get("POSTGRES_READONLY_URL") or "").strip()
        if ro_url:
            if _is_placeholder(ro_url):
                raise PostgresConfigError("READONLY_DATABASE_URL is still set to a placeholder value.")
            return _parse_dsn_metadata(ro_url, schema=schema, sslmode=sslmode)

        host = (os.environ.get("POSTGRES_HOST") or "localhost").strip()
        port = int(os.environ.get("POSTGRES_PORT") or "5432")
        database = database_override or (os.environ.get("POSTGRES_DB") or "ecommerce_rag").strip()
        user = (os.environ.get("POSTGRES_READONLY_USER") or "").strip()
        password = (os.environ.get("POSTGRES_READONLY_PASSWORD") or "").strip()
        if not user or not password or _is_placeholder(password):
            raise PostgresConfigError(
                "Read-only PostgreSQL credentials are not configured. Set READONLY_DATABASE_URL "
                "or POSTGRES_READONLY_USER and POSTGRES_READONLY_PASSWORD in .env."
            )
        dsn = _build_dsn(
            host=host,
            port=port,
            database=database,
            user=user,
            password=password,
            sslmode=sslmode,
        )
        return PostgresConfig(
            dsn=dsn,
            host=host,
            port=port,
            database=database,
            user=user,
            schema=schema,
            sslmode=sslmode,
        )

    db_url = (os.environ.get("DATABASE_URL") or os.environ.get("POSTGRES_URL") or "").strip()
    if db_url and not database_override:
        if _is_placeholder(db_url):
            raise PostgresConfigError("DATABASE_URL is still set to a placeholder value.")
        return _parse_dsn_metadata(db_url, schema=schema, sslmode=sslmode)

    host = (os.environ.get("POSTGRES_HOST") or "localhost").strip()
    port = int(os.environ.get("POSTGRES_PORT") or "5432")
    database = database_override or (os.environ.get("POSTGRES_DB") or "ecommerce_rag").strip()
    user = (os.environ.get("POSTGRES_USER") or "").strip()
    password = (os.environ.get("POSTGRES_PASSWORD") or "").strip()

    if not user or not password or _is_placeholder(password):
        raise PostgresConfigError(
            "PostgreSQL credentials are not configured. Set DATABASE_URL or "
            "POSTGRES_HOST, POSTGRES_PORT, POSTGRES_DB, POSTGRES_USER, and POSTGRES_PASSWORD in .env."
        )

    dsn = _build_dsn(
        host=host,
        port=port,
        database=database,
        user=user,
        password=password,
        sslmode=sslmode,
    )
    return PostgresConfig(
        dsn=dsn,
        host=host,
        port=port,
        database=database,
        user=user,
        schema=schema,
        sslmode=sslmode,
    )


def get_pg_connection(
    *,
    readonly: bool = False,
    env_path: Path | str | None = None,
    database_override: str | None = None,
    autocommit: bool = False,
    connect_timeout: int = 5,
) -> psycopg.Connection:
    """Open a single psycopg connection with dict_row row_factory."""
    cfg = load_postgres_config(
        readonly=readonly,
        env_path=env_path,
        database_override=database_override,
    )
    try:
        return psycopg.connect(
            cfg.dsn,
            row_factory=dict_row,
            autocommit=autocommit,
            connect_timeout=connect_timeout,
            prepare_threshold=None,
        )
    except psycopg.Error as exc:
        raise PostgresConnectionError(
            f"Failed to connect to PostgreSQL at {cfg.sanitized_target()}: {type(exc).__name__}"
        ) from exc


class PostgresPoolManager:
    """Lifecycle-managed connection pool for PostgreSQL."""

    def __init__(
        self,
        *,
        readonly: bool = False,
        config: PostgresConfig | None = None,
        min_size: int = 1,
        max_size: int = 5,
        connect_timeout: float = 5.0,
    ) -> None:
        self.readonly = readonly
        self.config = config or load_postgres_config(readonly=readonly)
        self._pool: ConnectionPool | None = None
        self._min_size = min_size
        self._max_size = max_size
        self._connect_timeout = connect_timeout

    def _get_pool(self) -> ConnectionPool:
        if self._pool is None:
            try:
                self._pool = ConnectionPool(
                    conninfo=self.config.dsn,
                    min_size=self._min_size,
                    max_size=self._max_size,
                    timeout=self._connect_timeout,
                    open=True,
                    kwargs={
                        "row_factory": dict_row,
                        "prepare_threshold": None,
                        "connect_timeout": max(1, int(self._connect_timeout)),
                    },
                )
            except psycopg.Error as exc:
                raise PostgresConnectionError(
                    f"Unable to initialize PostgreSQL pool for {self.config.sanitized_target()}: "
                    f"{type(exc).__name__}"
                ) from exc
        return self._pool

    @contextmanager
    def connection(self) -> Iterator[psycopg.Connection]:
        """Borrow a pooled connection without masking caller psycopg SQL errors."""
        pool = self._get_pool()
        with pool.connection() as conn:
            yield conn

    def verify_connectivity(self) -> int:
        """Verify database connectivity and return the user table count in the configured schema."""
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT COUNT(*) AS table_count
                    FROM information_schema.tables
                    WHERE table_schema = %s AND table_type = 'BASE TABLE';
                    """,
                    (self.config.schema,),
                )
                row = cur.fetchone()
                return int(row["table_count"]) if row else 0

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    def __enter__(self) -> "PostgresPoolManager":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
