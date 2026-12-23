"""Strict read-only PostgreSQL SQL validator grounded in the extracted 15-table schema."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import psycopg
import sqlparse
from sqlparse.tokens import Comment, Punctuation, String

from db.pg_connection import PostgresPoolManager
from db.schema_extractor import DEFAULT_SCHEMA_JSON_PATH, PRIVATE_APP_TABLE_PREFIXES
from semantic_gen.validator import load_extracted_schema

DEFAULT_MAX_ROWS = 100

UNSAFE_KEYWORDS = {
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "TRUNCATE",
    "MERGE",
    "UPSERT",
    "GRANT",
    "REVOKE",
    "COPY",
    "CALL",
    "DO",
    "SET",
    "RESET",
    "SHOW",
    "EXPLAIN",
    "VACUUM",
    "ANALYZE",
    "REINDEX",
    "CLUSTER",
    "LOCK",
    "LISTEN",
    "NOTIFY",
    "UNLISTEN",
    "PREPARE",
    "EXECUTE",
    "DEALLOCATE",
    "BEGIN",
    "START",
    "COMMIT",
    "ROLLBACK",
    "SAVEPOINT",
    "RELEASE",
    "COMMENT",
    "SECURITY",
    "IMPORT",
    "REFRESH",
    "CHECKPOINT",
    "DISCARD",
    "LOAD",
    "ATTACH",
    "DETACH",
    "PRAGMA",
    "LOAD_EXTENSION",
}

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


class SQLValidationError(ValueError):
    """Raised when generated or supplied SQL fails safety or schema checks."""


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


def _strip_comments_and_strings(sql: str) -> str:
    """Remove string literals and SQL comments so structural scans never match inside literals."""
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


def _is_forbidden_system_or_private_name(name: str) -> str | None:
    """Return a rejection reason if an identifier targets PG system catalogs or private app tables."""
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
    """Validates PostgreSQL queries for read-only safety, schema validity, JOINs, and row limits."""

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
        self.table_columns: dict[str, set[str]] = {
            t_name: {col["name"] for col in t_data["columns"]}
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
    ) -> ValidatedSQL:
        """Run full safety, schema, JOIN, LIMIT, and read-only EXPLAIN checks on PostgreSQL SQL."""
        if not isinstance(sql, str) or not sql.strip():
            raise SQLValidationError("SQL query cannot be empty.")

        params = parameters if parameters is not None else []
        if not isinstance(params, (list, dict)):
            raise SQLValidationError("SQL parameters must be a list or dictionary.")

        # 1. Parse and enforce strictly one statement.
        statements = [
            stmt
            for stmt in sqlparse.parse(sql.strip())
            if any(
                not t.is_whitespace and t.ttype not in Comment and t.value != ";"
                for t in stmt.flatten()
            )
        ]
        if len(statements) != 1:
            raise SQLValidationError(
                f"Expected exactly 1 SQL statement, found {len(statements)}. Multiple statements are not allowed."
            )

        stmt = statements[0]
        flat_tokens = [
            tok for tok in stmt.flatten() if not tok.is_whitespace and tok.ttype not in Comment
        ]
        if not flat_tokens:
            raise SQLValidationError("SQL query contains no executable tokens.")

        semicolon_indices = [
            idx
            for idx, tok in enumerate(flat_tokens)
            if tok.ttype in Punctuation and tok.value == ";"
        ]
        if any(idx < len(flat_tokens) - 1 for idx in semicolon_indices):
            raise SQLValidationError("Multiple SQL statements or embedded semicolons are not allowed.")

        cleaned_sql = sql.strip().rstrip(";").strip()

        # 2. Enforce SELECT / WITH...SELECT only and reject unsafe keywords, catalogs, & private objects.
        first_token = flat_tokens[0]
        if first_token.value.upper() not in ("SELECT", "WITH"):
            raise SQLValidationError(
                f"Only read-only SELECT queries are allowed (found '{first_token.value}')."
            )

        for idx, tok in enumerate(flat_tokens):
            if tok.ttype in String:
                continue
            upper_val = tok.value.upper()
            if upper_val in UNSAFE_KEYWORDS:
                raise SQLValidationError(
                    f"Unsafe or non-read-only SQL keyword detected: '{upper_val}'."
                )
            if upper_val == "REPLACE":
                next_val = flat_tokens[idx + 1].value.upper() if idx + 1 < len(flat_tokens) else ""
                if idx == 0 or next_val == "INTO":
                    raise SQLValidationError("Unsafe SQL statement 'REPLACE' is not allowed.")
            if upper_val in FORBIDDEN_FUNCTIONS:
                raise SQLValidationError(
                    f"Forbidden PostgreSQL system function '{tok.value}' is not allowed."
                )
            forbidden_msg = _is_forbidden_system_or_private_name(tok.value)
            if forbidden_msg:
                raise SQLValidationError(forbidden_msg)

        # 3. Validate tables, aliases, qualified columns, and JOIN conditions against extracted schema.
        sanitized = _strip_comments_and_strings(cleaned_sql)
        if re.search(r"\$[A-Za-z0-9_]*\$", sanitized):
            raise SQLValidationError("PostgreSQL dollar-quoted strings are not allowed.")
        if re.search(r"\bSELECT\b", sanitized, flags=re.IGNORECASE) is None:
            raise SQLValidationError("Query must contain a SELECT clause.")
        if re.search(r"\bINTO\b", sanitized, flags=re.IGNORECASE):
            raise SQLValidationError("SELECT ... INTO statements are not allowed.")
        if re.search(
            r"\bFOR\s+(?:UPDATE|SHARE|NO\s+KEY\s+UPDATE|KEY\s+SHARE)\b",
            sanitized,
            flags=re.IGNORECASE,
        ):
            raise SQLValidationError("Row-locking clauses (FOR UPDATE/SHARE) are not allowed.")

        for func_match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", sanitized):
            fn_upper = func_match.group(1).upper()
            if fn_upper in FORBIDDEN_FUNCTIONS or fn_upper.startswith("PG_"):
                raise SQLValidationError(
                    f"Forbidden PostgreSQL function '{func_match.group(1)}' is not allowed."
                )

        cte_names = self._extract_cte_names(sanitized)
        alias_to_table, referenced_tables, cte_aliases = self._extract_and_validate_tables(
            sanitized, cte_names
        )
        self._validate_qualified_columns(sanitized, alias_to_table, cte_names, cte_aliases)
        self._validate_join_conditions(sanitized, alias_to_table)

        # 4. Normalize parameter placeholders for psycopg and enforce configurable max_rows LIMIT.
        normalized_sql, normalized_params = _normalize_placeholders(cleaned_sql, params)
        bounded_sql, wrapped = self._enforce_limit(normalized_sql)

        # 5. Validate full PostgreSQL syntax and unqualified column names via read-only EXPLAIN.
        self._explain_query_plan(bounded_sql, normalized_params)

        return ValidatedSQL(
            original_sql=cleaned_sql,
            validated_sql=bounded_sql,
            parameters=normalized_params,
            referenced_tables=sorted(referenced_tables),
            limit_applied=self.max_rows,
            limit_enforced_by_wrapper=wrapped,
        )

    @staticmethod
    def _extract_cte_names(sanitized_sql: str) -> set[str]:
        cte_names: set[str] = set()
        if not re.match(r"^\s*WITH\b", sanitized_sql, flags=re.IGNORECASE):
            return cte_names
        for match in re.finditer(
            r"(?:\bWITH(?:\s+RECURSIVE)?\b|,)\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s+AS\s*\(",
            sanitized_sql,
            flags=re.IGNORECASE,
        ):
            cte_names.add(match.group(1).lower())
        return cte_names

    def _extract_and_validate_tables(
        self,
        sanitized_sql: str,
        cte_names: set[str],
    ) -> tuple[dict[str, str], set[str], set[str]]:
        """Extract FROM/JOIN physical tables, aliases, and CTE aliases, verifying all tables exist."""
        alias_to_table: dict[str, str] = {}
        referenced_tables: set[str] = set()
        cte_aliases: set[str] = set()

        sql_clause_keywords = {
            "WHERE",
            "JOIN",
            "INNER",
            "LEFT",
            "RIGHT",
            "FULL",
            "CROSS",
            "NATURAL",
            "ON",
            "USING",
            "GROUP",
            "HAVING",
            "ORDER",
            "LIMIT",
            "OFFSET",
            "UNION",
            "INTERSECT",
            "EXCEPT",
            "SET",
            "VALUES",
            "SELECT",
            "AS",
            "FETCH",
            "FOR",
        }

        clause_pattern = re.compile(
            r"\b(FROM|JOIN)\s+(.+?)(?=\b(?:WHERE|INNER|LEFT|RIGHT|FULL|CROSS|NATURAL|JOIN|ON|USING|GROUP|HAVING|ORDER|LIMIT|OFFSET|FETCH|UNION|INTERSECT|EXCEPT)\b|\)|$)",
            flags=re.IGNORECASE | re.DOTALL,
        )
        item_pattern = re.compile(
            r"^\s*(?:([\"`\[]?[A-Za-z_][A-Za-z0-9_]*[\"`\]]?)\s*\.\s*)?"
            r"([\"`\[]?[A-Za-z_][A-Za-z0-9_]*[\"`\]]?)"
            r"(?:\s+(?:AS\s+)?([\"`\[]?[A-Za-z_][A-Za-z0-9_]*[\"`\]]?))?\s*$",
            flags=re.IGNORECASE,
        )

        for match in clause_pattern.finditer(sanitized_sql):
            keyword = match.group(1).upper()
            target_expr = match.group(2).strip()
            # Ignore `FROM` inside function calls like `EXTRACT(YEAR FROM order_date)`.
            prefix_slice = sanitized_sql[: match.start()]
            if keyword == "FROM" and re.search(
                r"\b(?:EXTRACT|TRIM|SUBSTRING|OVERLAY|POSITION)\s*\([^)]*$",
                prefix_slice,
                flags=re.IGNORECASE,
            ):
                continue

            if target_expr.startswith("("):
                continue

            comma_parts = target_expr.split(",") if keyword == "FROM" else [target_expr]
            for part in comma_parts:
                item_match = item_pattern.match(part)
                if not item_match:
                    continue

                raw_schema = item_match.group(1)
                if raw_schema:
                    schema_clean = _strip_identifier_quotes(raw_schema)
                    forbidden = _is_forbidden_system_or_private_name(schema_clean)
                    if forbidden:
                        raise SQLValidationError(forbidden)
                    if schema_clean.lower() != self.pg_schema.lower():
                        raise SQLValidationError(
                            f"Access to schema '{schema_clean}' is not allowed. "
                            f"Only schema '{self.pg_schema}' business tables may be queried."
                        )

                raw_table = _strip_identifier_quotes(item_match.group(2))
                lower_table = raw_table.lower()

                forbidden_tbl = _is_forbidden_system_or_private_name(raw_table)
                if forbidden_tbl:
                    raise SQLValidationError(forbidden_tbl)

                if not raw_schema and lower_table in cte_names:
                    raw_alias = item_match.group(3)
                    if raw_alias:
                        alias = _strip_identifier_quotes(raw_alias)
                        if alias.upper() not in sql_clause_keywords:
                            cte_aliases.add(alias.lower())
                    continue

                matched_table = next(
                    (t for t in self.tables if t.lower() == lower_table),
                    None,
                )
                if matched_table is None:
                    raise SQLValidationError(
                        f"Unknown table '{raw_table}'. Only tables from the extracted schema "
                        f"({len(self.tables)} tables) may be queried."
                    )

                referenced_tables.add(matched_table)
                alias_to_table[matched_table.lower()] = matched_table

                raw_alias = item_match.group(3)
                if raw_alias:
                    alias = _strip_identifier_quotes(raw_alias)
                    if alias.upper() not in sql_clause_keywords:
                        alias_to_table[alias.lower()] = matched_table

        if not referenced_tables:
            raise SQLValidationError(
                "Query must reference at least one valid table from the e-commerce schema."
            )

        return alias_to_table, referenced_tables, cte_aliases

    def _validate_qualified_columns(
        self,
        sanitized_sql: str,
        alias_to_table: dict[str, str],
        cte_names: set[str],
        cte_aliases: set[str] | None = None,
    ) -> None:
        """Verify every table.column or alias.column reference exists in the schema."""
        virtual_aliases = set(cte_names) | set(cte_aliases or ())
        subquery_aliases: set[str] = set()
        for m in re.finditer(
            r"\)\s*(?:AS\s+)?([A-Za-z_][A-Za-z0-9_]*)",
            sanitized_sql,
            flags=re.IGNORECASE,
        ):
            subquery_aliases.add(m.group(1).lower())

        # Support schema.table.column as well as table.column / alias.column.
        for match in re.finditer(
            r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\.\s*([A-Za-z_*][A-Za-z0-9_]*)(?:\s*\.\s*([A-Za-z_*][A-Za-z0-9_]*))?",
            sanitized_sql,
        ):
            first = match.group(1).lower()
            second = match.group(2)
            third = match.group(3)

            if third is not None:
                if first != self.pg_schema.lower():
                    raise SQLValidationError(f"Access to schema '{match.group(1)}' is not allowed.")
                qualifier = second.lower()
                col_name = third
            else:
                if first == self.pg_schema.lower() and second.lower() in alias_to_table:
                    continue
                qualifier = first
                col_name = second

            if qualifier in virtual_aliases or qualifier in subquery_aliases:
                continue

            if qualifier not in alias_to_table:
                raise SQLValidationError(
                    f"Unknown table or alias '{match.group(1)}' in '{match.group(0)}'."
                )

            actual_table = alias_to_table[qualifier]
            if col_name == "*":
                continue

            valid_cols = {c.lower() for c in self.table_columns[actual_table]}
            if col_name.lower() not in valid_cols:
                raise SQLValidationError(
                    f"Unknown column '{col_name}' on table '{actual_table}'."
                )

    def _validate_join_conditions(
        self,
        sanitized_sql: str,
        alias_to_table: dict[str, str],
    ) -> None:
        """Verify JOIN ON conditions between schema tables reference valid key/FK columns."""
        on_pattern = re.compile(
            r"\bJOIN\b.+?\bON\s+(.+?)(?=\b(?:INNER|LEFT|RIGHT|FULL|CROSS|NATURAL|JOIN|WHERE|GROUP|HAVING|ORDER|LIMIT|FETCH|UNION)\b|$)",
            flags=re.IGNORECASE | re.DOTALL,
        )
        eq_pattern = re.compile(
            r"\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\s*=\s*"
            r"([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)"
        )

        for on_match in on_pattern.finditer(sanitized_sql):
            on_expr = on_match.group(1)
            for eq_match in eq_pattern.finditer(on_expr):
                q1, c1, q2, c2 = eq_match.groups()
                t1 = alias_to_table.get(q1.lower())
                t2 = alias_to_table.get(q2.lower())
                if not t1 or not t2:
                    continue

                c1_l = c1.lower()
                c2_l = c2.lower()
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
                    f"Invalid JOIN condition '{t1}.{c1} = {t2}.{c2}': "
                    "JOINs must connect valid primary-key or foreign-key columns."
                )

    def _enforce_limit(self, cleaned_sql: str) -> tuple[str, bool]:
        """Ensure top-level query never returns more than max_rows."""
        sanitized = _strip_comments_and_strings(cleaned_sql)
        depth = 0
        top_level_chars: list[str] = []
        for ch in sanitized:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif depth == 0:
                top_level_chars.append(ch)
        top_level = "".join(top_level_chars)

        limit_match = re.search(r"\bLIMIT\s+(\d+)\b", top_level, flags=re.IGNORECASE)
        if limit_match:
            requested_limit = int(limit_match.group(1))
            if requested_limit <= self.max_rows:
                return cleaned_sql, False
            return f"SELECT * FROM (\n{cleaned_sql}\n) AS _limited_query LIMIT {self.max_rows}", True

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
