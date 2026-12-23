"""AST-based read-only PostgreSQL SQL validator with role table/column RBAC enforcement."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import psycopg
import sqlglot
import sqlparse
from sqlglot import exp
from sqlglot.errors import ParseError as SqlglotParseError
from sqlglot.optimizer.scope import build_scope
from sqlparse.tokens import Comment, String

from db.pg_connection import PostgresPoolManager
from db.schema_extractor import DEFAULT_SCHEMA_JSON_PATH, PRIVATE_APP_TABLE_PREFIXES
from semantic_gen.validator import load_extracted_schema

DEFAULT_MAX_ROWS = 100

FORBIDDEN_SYSTEM_NAMES = {
    "INFORMATION_SCHEMA",
    "PG_CATALOG",
    "PG_TOAST",
    "SQLITE_MASTER",
    "SQLITE_SCHEMA",
    "SQLITE_TEMP_MASTER",
}

FORBIDDEN_FUNCTIONS = {
    "PG_SLEEP",
    "PG_READ_FILE",
    "PG_READ_BINARY_FILE",
    "PG_STAT_FILE",
    "PG_LS_DIR",
    "PG_TERMINATE_BACKEND",
    "PG_CANCEL_BACKEND",
    "PG_ADVISORY_LOCK",
    "LO_IMPORT",
    "LO_EXPORT",
    "LO_GET",
    "LO_PUT",
    "DBLINK",
    "DBLINK_EXEC",
    "DBLINK_CONNECT",
    "QUERY_TO_XML",
    "CURRENT_SETTING",
    "SET_CONFIG",
    "CURRENT_USER",
    "SESSION_USER",
    "CURRENT_DATABASE",
    "CURRENT_SCHEMA",
    "VERSION",
    "INET_SERVER_ADDR",
    "INET_SERVER_PORT",
    "INET_CLIENT_ADDR",
    "LOAD_EXTENSION",
}

_FORBIDDEN_AST_TYPES: tuple[type[exp.Expression], ...] = tuple(
    cls
    for cls in (
        getattr(exp, name, None)
        for name in (
            "Insert",
            "Update",
            "Delete",
            "Drop",
            "Create",
            "Alter",
            "Merge",
            "Command",
            "Into",
            "Lock",
            "Grant",
            "Revoke",
            "Copy",
            "TruncateTable",
            "Set",
            "Transaction",
            "Commit",
            "Rollback",
            "Pragma",
            "LoadData",
            "Attach",
            "Detach",
        )
    )
    if isinstance(cls, type)
)

_ALLOWED_ROOT_TYPES: tuple[type[exp.Expression], ...] = tuple(
    cls
    for cls in (
        getattr(exp, name, None)
        for name in ("Select", "Union", "Intersect", "Except", "Subquery")
    )
    if isinstance(cls, type)
)


class SQLValidationError(ValueError):
    """Raised when generated or supplied SQL fails safety, AST, schema, or role checks."""


@dataclass(frozen=True)
class ValidatedSQL:
    """Validated, limit-bounded read-only PostgreSQL SQL ready for execution."""

    original_sql: str
    validated_sql: str
    parameters: list[Any] | dict[str, Any] = field(default_factory=list)
    referenced_tables: list[str] = field(default_factory=list)
    limit_applied: int = DEFAULT_MAX_ROWS
    limit_enforced_by_wrapper: bool = False


def _strip_identifier_quotes(ident: str) -> str:
    cleaned = ident.strip()
    if len(cleaned) >= 2 and (
        (cleaned[0] == '"' and cleaned[-1] == '"')
        or (cleaned[0] == "`" and cleaned[-1] == "`")
        or (cleaned[0] == "[" and cleaned[-1] == "]")
    ):
        return cleaned[1:-1].strip()
    return cleaned


def _normalize_placeholders(
    sql: str,
    parameters: list[Any] | dict[str, Any],
) -> tuple[str, list[Any] | dict[str, Any]]:
    """Convert SQLite-style '?' or ':name' placeholders outside strings/comments to psycopg style."""
    if not parameters:
        return sql, parameters

    parsed = sqlparse.parse(sql)
    rebuilt: list[str] = []
    for stmt in parsed:
        for tok in stmt.flatten():
            if tok.ttype in Comment or tok.ttype in String:
                rebuilt.append(tok.value)
                continue
            val = tok.value
            if isinstance(parameters, list) and "?" in val:
                val = val.replace("?", "%s")
            elif isinstance(parameters, dict) and ":" in val:
                # Match ':param' while preserving PostgreSQL '::type' casts.
                val = re.sub(r"(?<!:):([A-Za-z_][A-Za-z0-9_]*)", r"%(\1)s", val)
            rebuilt.append(val)
    return "".join(rebuilt), parameters


def _prepare_sql_for_ast_parse(sql: str) -> str:
    """Replace psycopg %s / %(name)s placeholders with neutral literals strictly for AST parsing."""
    parsed = sqlparse.parse(sql)
    rebuilt: list[str] = []
    for stmt in parsed:
        for tok in stmt.flatten():
            if tok.ttype in Comment or tok.ttype in String:
                rebuilt.append(tok.value)
                continue
            val = tok.value
            val = re.sub(r"%\([A-Za-z_][A-Za-z0-9_]*\)s", "NULL", val)
            val = re.sub(r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])", "NULL", val)
            rebuilt.append(val)
    return "".join(rebuilt)


def _strip_comments_and_strings(sql: str) -> str:
    """Remove string literals and SQL comments for fast lexical safety scans."""
    parsed = sqlparse.parse(sql)
    parts: list[str] = []
    for stmt in parsed:
        for tok in stmt.flatten():
            if tok.ttype in Comment or tok.is_whitespace:
                parts.append(" ")
            elif tok.ttype in String:
                parts.append(" '' ")
            else:
                parts.append(tok.value)
    return "".join(parts)


def _is_forbidden_system_or_private_name(name: str) -> str | None:
    clean = _strip_identifier_quotes(name).lower()
    if not clean:
        return None
    upper = clean.upper()
    if upper in FORBIDDEN_SYSTEM_NAMES or clean.startswith("pg_") or clean.startswith("sqlite_"):
        return f"Access to system object '{name}' is not allowed."
    if clean.startswith(PRIVATE_APP_TABLE_PREFIXES):
        return f"Access to application-private table '{name}' is not allowed."
    return None


class SQLValidator:
    """Validates PostgreSQL SQL via sqlglot AST, schema/JOIN checks, RBAC, LIMIT, and EXPLAIN."""

    def __init__(
        self,
        schema_path: Path | str = DEFAULT_SCHEMA_JSON_PATH,
        pg_pool: PostgresPoolManager | None = None,
        pg_schema: str = "public",
        max_rows: int = DEFAULT_MAX_ROWS,
        validate_via_db: bool = True,
        explain_fn: Callable[[str, list[Any] | dict[str, Any]], None] | None = None,
    ) -> None:
        self.schema_path = Path(schema_path)
        self.pg_pool = pg_pool
        self.pg_schema = pg_schema.strip() or "public"
        self.max_rows = max_rows
        self.validate_via_db = validate_via_db
        self._explain_fn = explain_fn

        schema = load_extracted_schema(self.schema_path)
        self.tables: dict[str, dict[str, Any]] = schema["tables"]
        self.tables_lower: dict[str, str] = {t.lower(): t for t in self.tables}
        self.table_columns: dict[str, set[str]] = {
            t_name: {col["name"] for col in t_data["columns"]}
            for t_name, t_data in self.tables.items()
        }
        self.table_columns_lower: dict[str, set[str]] = {
            t_name: {col["name"].lower() for col in t_data["columns"]}
            for t_name, t_data in self.tables.items()
        }
        self.key_columns: dict[str, set[str]] = {}
        self.fk_edges: set[tuple[str, str, str, str]] = set()
        self.fk_targets: dict[tuple[str, str], set[tuple[str, str]]] = {}
        for t_name, t_data in self.tables.items():
            keys = set(t_data.get("primary_keys", []))
            for pk_col in keys:
                self.fk_targets.setdefault((t_name, pk_col.lower()), set()).add(
                    (t_name, pk_col.lower())
                )
            for fk in t_data.get("foreign_keys", []):
                keys.add(fk["column"])
                ref_t = fk["referenced_table"]
                ref_c = fk["referenced_column"]
                self.fk_edges.add((t_name, fk["column"], ref_t, ref_c))
                self.fk_edges.add((ref_t, ref_c, t_name, fk["column"]))
                self.fk_targets.setdefault((t_name, fk["column"].lower()), set()).add(
                    (ref_t, ref_c.lower())
                )
            self.key_columns[t_name] = keys

    def validate(
        self,
        sql: str,
        parameters: list[Any] | dict[str, Any] | None = None,
        allowed_tables: set[str] | frozenset[str] | None = None,
        blocked_columns: set[str] | frozenset[str] | None = None,
        role_name: str | None = None,
    ) -> ValidatedSQL:
        """Run AST parsing, safety, RBAC, schema, JOIN, LIMIT, and read-only EXPLAIN checks."""
        if not isinstance(sql, str) or not sql.strip():
            raise SQLValidationError("SQL query cannot be empty.")

        params = parameters if parameters is not None else []
        if not isinstance(params, (list, dict)):
            raise SQLValidationError("SQL parameters must be a list or dictionary.")

        cleaned_sql = sql.strip().rstrip(";").strip()
        sanitized = _strip_comments_and_strings(cleaned_sql)
        if re.search(r"\$[A-Za-z0-9_]*\$", sanitized):
            raise SQLValidationError("PostgreSQL dollar-quoted strings are not allowed.")
        if re.search(r"\bSELECT\s+[^;]*\bINTO\b", sanitized, flags=re.IGNORECASE):
            raise SQLValidationError("SELECT ... INTO statements are not allowed.")
        if re.search(
            r"\bFOR\s+(?:UPDATE|SHARE|NO\s+KEY\s+UPDATE|KEY\s+SHARE)\b",
            sanitized,
            flags=re.IGNORECASE,
        ):
            raise SQLValidationError("Row-locking clauses (FOR UPDATE/SHARE) are not allowed.")

        # 1. Normalize parameter placeholders first, then parse into a real PostgreSQL AST.
        normalized_sql, normalized_params = _normalize_placeholders(cleaned_sql, params)
        parse_target = _prepare_sql_for_ast_parse(normalized_sql)
        try:
            parsed_statements = [
                node for node in sqlglot.parse(parse_target, read="postgres") if node is not None
            ]
        except SqlglotParseError as exc:
            raise SQLValidationError(f"Invalid SQL syntax: {exc}") from exc

        if len(parsed_statements) != 1:
            raise SQLValidationError(
                f"Expected exactly 1 SQL statement, found {len(parsed_statements)}. "
                "Multiple statements are not allowed."
            )

        root = parsed_statements[0]
        if not isinstance(root, _ALLOWED_ROOT_TYPES):
            raise SQLValidationError(
                f"Only read-only SELECT queries are allowed (found '{type(root).__name__}')."
            )

        # 2. Walk entire AST to block forbidden nodes, functions, locking, and system objects.
        for node in root.walk():
            if _FORBIDDEN_AST_TYPES and isinstance(node, _FORBIDDEN_AST_TYPES):
                raise SQLValidationError(
                    f"Unsafe or non-read-only SQL construct detected: '{type(node).__name__}'."
                )
            if isinstance(node, exp.Func):
                fn_name = (
                    node.name
                    if isinstance(node, exp.Anonymous)
                    else (node.sql_name() if hasattr(node, "sql_name") else type(node).__name__)
                )
                fn_upper = str(fn_name or "").upper()
                if fn_upper in FORBIDDEN_FUNCTIONS or fn_upper.startswith("PG_"):
                    raise SQLValidationError(
                        f"Forbidden PostgreSQL function '{fn_name}' is not allowed."
                    )
            if isinstance(node, (exp.CurrentUser, exp.CurrentSchema, exp.CurrentCatalog)):
                raise SQLValidationError(
                    f"Forbidden PostgreSQL system expression '{node.sql(dialect='postgres')}' is not allowed."
                )
            if isinstance(node, exp.Table):
                for part in (node.catalog, node.db, node.name):
                    if part:
                        msg = _is_forbidden_system_or_private_name(part)
                        if msg:
                            raise SQLValidationError(msg)

        # Guard against parser-unrecognized function keywords like current_database() / version().
        for fn_match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", sanitized):
            fn_upper = fn_match.group(1).upper()
            if fn_upper in FORBIDDEN_FUNCTIONS or fn_upper.startswith("PG_"):
                raise SQLValidationError(
                    f"Forbidden PostgreSQL function '{fn_match.group(1)}' is not allowed."
                )

        # 3. Scope-aware table, alias, CTE, RBAC, column, wildcard, and JOIN validation.
        referenced_tables = self._validate_ast_scopes(
            root=root,
            allowed_tables=allowed_tables,
            blocked_columns=blocked_columns,
            role_name=role_name,
        )

        # 4. Enforce configurable max_rows LIMIT.
        bounded_sql, wrapped = self._enforce_limit(root, normalized_sql)

        # 5. Validate full PostgreSQL syntax and types via read-only EXPLAIN.
        self._explain_query_plan(bounded_sql, normalized_params)

        return ValidatedSQL(
            original_sql=cleaned_sql,
            validated_sql=bounded_sql,
            parameters=normalized_params,
            referenced_tables=sorted(referenced_tables),
            limit_applied=self.max_rows,
            limit_enforced_by_wrapper=wrapped,
        )

    def _build_blocked_map(
        self, blocked_columns: set[str] | frozenset[str] | None
    ) -> dict[str, set[str]]:
        blocked_map: dict[str, set[str]] = {}
        if not blocked_columns:
            return blocked_map
        for entry in blocked_columns:
            raw = str(entry).strip().lower()
            if "." in raw:
                t_part, c_part = raw.split(".", 1)
                blocked_map.setdefault(t_part.strip(), set()).add(c_part.strip())
        return blocked_map

    def _validate_ast_scopes(
        self,
        *,
        root: exp.Expression,
        allowed_tables: set[str] | frozenset[str] | None,
        blocked_columns: set[str] | frozenset[str] | None,
        role_name: str | None,
    ) -> set[str]:
        """Traverse every SELECT scope (CTEs, subqueries, outer query) with exact alias resolution."""
        label = role_name or "current role"
        allowed_lower = (
            {str(t).strip().lower() for t in allowed_tables if str(t).strip()}
            if allowed_tables is not None
            else None
        )
        blocked_map = self._build_blocked_map(blocked_columns)

        referenced_tables: set[str] = set()
        root_scope = build_scope(root)
        if root_scope is None:
            raise SQLValidationError("Query must contain a valid SELECT clause.")

        for scope in root_scope.traverse():
            # Map every source alias in this scope to either a physical table name or None (CTE/subquery).
            scope_table_map: dict[str, str | None] = {}
            physical_tables_in_scope: set[str] = set()

            for alias, source in scope.sources.items():
                alias_l = str(alias).strip().lower()
                if isinstance(source, exp.Table):
                    if source.catalog:
                        raise SQLValidationError(
                            f"Cross-database access via '{source.catalog}' is not allowed."
                        )
                    if source.db:
                        db_msg = _is_forbidden_system_or_private_name(source.db)
                        if db_msg:
                            raise SQLValidationError(db_msg)
                        if source.db.lower() != self.pg_schema.lower():
                            raise SQLValidationError(
                                f"Access to schema '{source.db}' is not allowed. "
                                f"Only schema '{self.pg_schema}' business tables may be queried."
                            )
                    tbl_raw = str(source.name or "").strip()
                    tbl_msg = _is_forbidden_system_or_private_name(tbl_raw)
                    if tbl_msg:
                        raise SQLValidationError(tbl_msg)
                    matched = self.tables_lower.get(tbl_raw.lower())
                    if matched is None:
                        raise SQLValidationError(
                            f"Unknown table '{tbl_raw}'. Only tables from the extracted schema "
                            f"({len(self.tables)} tables) may be queried."
                        )
                    if allowed_lower is not None and matched.lower() not in allowed_lower:
                        raise SQLValidationError(
                            f"Access denied for role '{label}': table '{matched}' is not permitted."
                        )
                    referenced_tables.add(matched)
                    physical_tables_in_scope.add(matched)
                    scope_table_map[alias_l] = matched
                    scope_table_map[matched.lower()] = matched
                else:
                    # CTE or derived subquery scope source (already validated recursively).
                    scope_table_map[alias_l] = None

            # Also track restricted columns exposed inside this scope.
            restricted_in_scope: dict[str, set[str]] = {
                tbl: blocked_map[tbl.lower()]
                for tbl in physical_tables_in_scope
                if tbl.lower() in blocked_map
            }

            # Check wildcard projections (SELECT * / alias.*) safely against restricted columns.
            select_expr = scope.expression
            if isinstance(select_expr, exp.Select):
                for proj in select_expr.expressions:
                    if isinstance(proj, exp.Star) and restricted_in_scope:
                        # Allow harmless COUNT(*) while blocking SELECT * projection of PII columns.
                        raise SQLValidationError(
                            f"Access denied for role '{label}': wildcard SELECT * is not allowed "
                            "on tables with restricted columns."
                        )
                    if isinstance(proj, exp.Column) and proj.is_star:
                        qual_l = str(proj.table or "").strip().lower()
                        target = scope_table_map.get(qual_l)
                        if target and target in restricted_in_scope:
                            raise SQLValidationError(
                                f"Access denied for role '{label}': wildcard '{qual_l}.*' exposes "
                                f"restricted columns on '{target}'."
                            )

            # Helper for correlated subqueries referencing an outer scope alias.
            def _resolve_alias_with_parents(alias_key: str) -> tuple[bool, str | None]:
                if alias_key in scope_table_map:
                    return True, scope_table_map[alias_key]
                parent = scope.parent
                while parent is not None:
                    if alias_key in parent.sources:
                        p_src = parent.sources[alias_key]
                        if isinstance(p_src, exp.Table):
                            return True, self.tables_lower.get(str(p_src.name or "").lower())
                        return True, None
                    parent = parent.parent
                return False, None

            # Validate every column reference directly owned by this scope.
            # Note: scope.columns includes direct columns in SELECT/WHERE/GROUP BY/HAVING/ORDER BY/ON.
            for col in scope.columns:
                if col.is_star:
                    # Skip COUNT(*) inside expressions; only block bare table.* projections above.
                    if col.table:
                        qual_l = str(col.table).strip().lower()
                        found, target = _resolve_alias_with_parents(qual_l)
                        if not found:
                            raise SQLValidationError(
                                f"Unknown table or alias '{col.table}' in '{col.sql(dialect='postgres')}'."
                            )
                        if target and target.lower() in blocked_map:
                            raise SQLValidationError(
                                f"Access denied for role '{label}': wildcard '{col.table}.*' exposes "
                                f"restricted columns on '{target}'."
                            )
                    continue

                qual = str(col.table or "").strip()
                col_name = str(col.name or "").strip()
                if not col_name:
                    continue

                if qual:
                    qual_l = qual.lower()
                    found, target = _resolve_alias_with_parents(qual_l)
                    if not found:
                        raise SQLValidationError(
                            f"Unknown table or alias '{qual}' in '{col.sql(dialect='postgres')}'."
                        )
                    if target is None:
                        # Column belongs to a CTE or derived subquery alias.
                        continue
                    if col_name.lower() not in self.table_columns_lower[target]:
                        raise SQLValidationError(
                            f"Unknown column '{col_name}' on table '{target}'."
                        )
                    if col_name.lower() in blocked_map.get(target.lower(), set()):
                        raise SQLValidationError(
                            f"Access denied for role '{label}': column '{target}.{col_name}' is restricted."
                        )
                else:
                    # Unqualified column: check blocked columns on any physical table in this scope.
                    for target, blocked_set in restricted_in_scope.items():
                        if col_name.lower() in blocked_set:
                            raise SQLValidationError(
                                f"Access denied for role '{label}': column '{target}.{col_name}' is restricted."
                            )

            # Validate JOIN ON equality conditions between physical tables in this scope.
            if isinstance(select_expr, exp.Select):
                for join in select_expr.args.get("joins") or []:
                    on_expr = join.args.get("on")
                    if on_expr is None:
                        continue
                    for eq_node in on_expr.find_all(exp.EQ):
                        left, right = eq_node.left, eq_node.right
                        if not (isinstance(left, exp.Column) and isinstance(right, exp.Column)):
                            continue
                        if not (left.table and right.table):
                            continue
                        t1 = scope_table_map.get(str(left.table).lower())
                        t2 = scope_table_map.get(str(right.table).lower())
                        if not (t1 and t2):
                            continue
                        c1_l = str(left.name).lower()
                        c2_l = str(right.name).lower()
                        is_direct_fk = any(
                            (e[0] == t1 and e[1].lower() == c1_l and e[2] == t2 and e[3].lower() == c2_l)
                            for e in self.fk_edges
                        )
                        if is_direct_fk:
                            continue
                        t1_keys = {k.lower() for k in self.key_columns.get(t1, set())}
                        t2_keys = {k.lower() for k in self.key_columns.get(t2, set())}
                        shared_targets = self.fk_targets.get((t1, c1_l), set()) & self.fk_targets.get(
                            (t2, c2_l), set()
                        )
                        if c1_l in t1_keys and c2_l in t2_keys and (c1_l == c2_l or shared_targets):
                            continue
                        raise SQLValidationError(
                            f"Invalid JOIN condition '{t1}.{left.name} = {t2}.{right.name}': "
                            "JOINs must connect valid primary-key or foreign-key columns."
                        )

        if not referenced_tables:
            raise SQLValidationError(
                "Query must reference at least one valid table from the e-commerce schema."
            )
        return referenced_tables

    def _enforce_limit(self, root: exp.Expression, cleaned_sql: str) -> tuple[str, bool]:
        """Ensure top-level query never returns more than max_rows."""
        limit_node = root.args.get("limit")
        if isinstance(limit_node, exp.Limit) and isinstance(limit_node.expression, exp.Literal):
            try:
                requested_limit = int(limit_node.expression.this)
                if 0 <= requested_limit <= self.max_rows:
                    return cleaned_sql, False
            except (TypeError, ValueError):
                pass
        return f"SELECT * FROM (\n{cleaned_sql}\n) AS _limited_query LIMIT {self.max_rows}", True

    def _explain_query_plan(
        self,
        sql: str,
        parameters: list[Any] | dict[str, Any],
    ) -> None:
        """Use PostgreSQL EXPLAIN in a rolled-back read-only transaction to verify syntax & columns."""
        if not self.validate_via_db:
            return

        if self._explain_fn is not None:
            self._explain_fn(sql, parameters)
            return

        pool = self.pg_pool or PostgresPoolManager(readonly=True)
        owns_pool = self.pg_pool is None
        try:
            with pool.connection() as conn:
                try:
                    with conn.cursor() as cur:
                        cur.execute("BEGIN READ ONLY;")
                        cur.execute("SET LOCAL statement_timeout = 3000;")
                        explain_sql = f"EXPLAIN (FORMAT TEXT) {sql}"
                        if parameters:
                            cur.execute(explain_sql, parameters)
                        else:
                            cur.execute(explain_sql)
                except psycopg.Error as exc:
                    raise SQLValidationError(f"PostgreSQL schema/syntax check failed: {exc}") from exc
                finally:
                    try:
                        conn.rollback()
                    except psycopg.Error:
                        pass
        finally:
            if owns_pool:
                pool.close()
