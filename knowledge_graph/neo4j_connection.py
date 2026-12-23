"""Neo4j AuraDB connection management using the official Neo4j Python driver."""

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from dotenv import dotenv_values
from neo4j import Driver, GraphDatabase, ManagedTransaction, unit_of_work
from neo4j.exceptions import AuthError, Neo4jError, ServiceUnavailable

from db.connection import PROJECT_ROOT

_T = TypeVar("_T")
_VALID_URI_SCHEMES = ("neo4j://", "neo4j+s://", "neo4j+ssc://", "bolt://", "bolt+s://", "bolt+ssc://")
_PLACEHOLDER_MARKERS = ("your_aura", "your-aura", "<instance", "<your", "changeme", "placeholder")


class Neo4jConfigError(RuntimeError):
    """Raised when Neo4j AuraDB environment variables are missing or placeholders."""


class Neo4jConnectionError(RuntimeError):
    """Raised when connecting to or authenticating with Neo4j AuraDB fails."""


@dataclass(frozen=True)
class Neo4jConfig:
    """Validated Neo4j AuraDB configuration (password masked from repr)."""

    uri: str
    username: str
    password: str = field(repr=False)
    database: str = "neo4j"


def _clean_env_value(value: str | None) -> str:
    """Strip whitespace and matching surrounding single/double quotes."""
    cleaned = (value or "").strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        cleaned = cleaned[1:-1].strip()
    return cleaned


def _looks_like_placeholder(value: str, check_angle_brackets: bool = False) -> bool:
    lowered = value.strip().lower()
    if any(marker in lowered for marker in _PLACEHOLDER_MARKERS):
        return True
    if check_angle_brackets and ("<" in lowered or ">" in lowered):
        return True
    return False


def _resolve_setting(
    key: str,
    dotenv_map: dict[str, str | None],
    default: str = "",
    check_angle_brackets: bool = False,
) -> str:
    """Prefer valid shell env vars, falling back to .env if shell value is empty or a placeholder."""
    shell_val = _clean_env_value(os.environ.get(key))
    file_val = _clean_env_value(dotenv_map.get(key))

    if shell_val and not _looks_like_placeholder(shell_val, check_angle_brackets=check_angle_brackets):
        return shell_val
    if file_val:
        return file_val
    if shell_val:
        return shell_val
    return default


def has_valid_neo4j_config(env_path: Path | str | None = None) -> bool:
    """Return True if valid, non-placeholder AuraDB credentials are configured."""
    try:
        load_neo4j_config(env_path=env_path)
        return True
    except Neo4jConfigError:
        return False


def load_neo4j_config(env_path: Path | str | None = None) -> Neo4jConfig:
    """Load and validate Neo4j AuraDB credentials from .env / environment variables."""
    target_env = Path(env_path) if env_path is not None else (PROJECT_ROOT / ".env")
    dotenv_map: dict[str, str | None] = dotenv_values(target_env) if target_env.exists() else {}

    uri = _resolve_setting("NEO4J_URI", dotenv_map, check_angle_brackets=True)
    username = _resolve_setting("NEO4J_USERNAME", dotenv_map)
    password = _resolve_setting("NEO4J_PASSWORD", dotenv_map)
    database = _resolve_setting("NEO4J_DATABASE", dotenv_map, default="neo4j") or "neo4j"

    missing = [
        name
        for name, val in (
            ("NEO4J_URI", uri),
            ("NEO4J_USERNAME", username),
            ("NEO4J_PASSWORD", password),
        )
        if not val
    ]
    if missing:
        raise Neo4jConfigError(
            f"Missing required Neo4j environment variable(s): {', '.join(missing)}. "
            "Configure them in .env before connecting to AuraDB."
        )

    if _looks_like_placeholder(uri, check_angle_brackets=True) or not uri.startswith(_VALID_URI_SCHEMES):
        scheme_hint = uri.split("://", 1)[0] if "://" in uri else "missing scheme"
        raise Neo4jConfigError(
            f"NEO4J_URI is missing or still set to a placeholder/invalid URI (detected: {scheme_hint}). "
            "Set a valid AuraDB URI (for example, neo4j+s://<instance-id>.databases.neo4j.io) in .env."
        )

    if _looks_like_placeholder(password):
        raise Neo4jConfigError(
            "NEO4J_PASSWORD is still set to a placeholder value. "
            "Set your actual AuraDB password in .env without committing it."
        )

    return Neo4jConfig(
        uri=uri,
        username=username,
        password=password,
        database=database,
    )


def _ensure_ssl_ca_bundle() -> None:
    """Default SSL_CERT_FILE to certifi's CA bundle when Windows Python lacks a default cafile."""
    if os.environ.get("SSL_CERT_FILE", "").strip():
        return
    try:
        import certifi

        ca_path = certifi.where()
        if ca_path and Path(ca_path).exists():
            os.environ["SSL_CERT_FILE"] = ca_path
    except ImportError:
        pass


class Neo4jConnectionManager:
    """Context-managed Neo4j driver wrapper with connectivity checks and clean shutdown."""

    def __init__(
        self,
        config: Neo4jConfig | None = None,
        driver: Driver | Any | None = None,
        env_path: Path | str | None = None,
        verify_on_init: bool = True,
        query_timeout_seconds: float | None = None,
    ) -> None:
        self.config = config or load_neo4j_config(env_path=env_path)
        env_timeout = os.environ.get("NEO4J_QUERY_TIMEOUT_SECONDS")
        self.query_timeout_seconds = (
            float(query_timeout_seconds)
            if query_timeout_seconds is not None
            else (float(env_timeout) if env_timeout else 10.0)
        )
        self._driver: Driver | Any | None = None
        self._owns_driver = driver is None

        if driver is None:
            _ensure_ssl_ca_bundle()

        try:
            self._driver = (
                driver
                if driver is not None
                else GraphDatabase.driver(
                    self.config.uri,
                    auth=(self.config.username, self.config.password),
                )
            )
            if verify_on_init:
                self.verify_connectivity()
        except Neo4jConnectionError:
            self.close()
            raise
        except AuthError as exc:
            self.close()
            raise Neo4jConnectionError(
                f"Neo4j authentication failed for user '{self.config.username}' at '{self.config.uri}'."
            ) from exc
        except (ServiceUnavailable, Neo4jError, OSError, ValueError) as exc:
            self.close()
            raise Neo4jConnectionError(
                f"Failed to connect to Neo4j AuraDB at '{self.config.uri}': {type(exc).__name__}: {exc}"
            ) from exc

    @property
    def driver(self) -> Driver | Any:
        if self._driver is None:
            raise Neo4jConnectionError("Neo4j driver is closed.")
        return self._driver

    def verify_connectivity(self) -> None:
        """Verify that the Neo4j driver can reach and authenticate with AuraDB."""
        try:
            self.driver.verify_connectivity()
        except AuthError as exc:
            raise Neo4jConnectionError(
                f"Neo4j authentication failed for user '{self.config.username}' at '{self.config.uri}'."
            ) from exc
        except (ServiceUnavailable, Neo4jError, OSError) as exc:
            raise Neo4jConnectionError(
                f"Neo4j connectivity check failed for '{self.config.uri}': {type(exc).__name__}: {exc}"
            ) from exc

    def execute_write(
        self,
        work_fn: Callable[[ManagedTransaction], _T],
        *,
        timeout: float | None = None,
    ) -> _T:
        """Execute a unit of write work inside a timeout-bounded managed Neo4j transaction."""
        effective_timeout = max(0.5, float(timeout if timeout is not None else self.query_timeout_seconds))
        wrapped = unit_of_work(timeout=effective_timeout)(work_fn)
        try:
            with self.driver.session(database=self.config.database) as session:
                return session.execute_write(wrapped)
        except AuthError as exc:
            raise Neo4jConnectionError(
                f"Neo4j authentication failed on database '{self.config.database}'."
            ) from exc
        except (ServiceUnavailable, Neo4jError) as exc:
            raise Neo4jConnectionError(
                f"Neo4j write transaction failed on '{self.config.database}': {type(exc).__name__}"
            ) from exc

    def execute_read(
        self,
        work_fn: Callable[[ManagedTransaction], _T],
        *,
        timeout: float | None = None,
    ) -> _T:
        """Execute a unit of read work inside a timeout-bounded managed Neo4j transaction."""
        effective_timeout = max(0.5, float(timeout if timeout is not None else self.query_timeout_seconds))
        wrapped = unit_of_work(timeout=effective_timeout)(work_fn)
        try:
            with self.driver.session(database=self.config.database) as session:
                return session.execute_read(wrapped)
        except AuthError as exc:
            raise Neo4jConnectionError(
                f"Neo4j authentication failed on database '{self.config.database}'."
            ) from exc
        except (ServiceUnavailable, Neo4jError) as exc:
            raise Neo4jConnectionError(
                f"Neo4j read transaction failed on '{self.config.database}': {type(exc).__name__}"
            ) from exc

    def run_schema_statement(self, query: str) -> None:
        """Run a schema DDL statement (constraint/index) in auto-commit session mode."""
        try:
            with self.driver.session(database=self.config.database) as session:
                session.run(query).consume()
        except (ServiceUnavailable, Neo4jError) as exc:
            raise Neo4jConnectionError(
                f"Neo4j schema statement failed: {exc}"
            ) from exc

    def close(self) -> None:
        """Close the underlying Neo4j driver if open."""
        if self._driver is not None:
            try:
                if self._owns_driver or hasattr(self._driver, "close"):
                    self._driver.close()
            finally:
                self._driver = None

    def __enter__(self) -> "Neo4jConnectionManager":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

