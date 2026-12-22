"""Unit and conditional live-integration tests for Neo4j AuraDB Knowledge Graph migration."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from neo4j.exceptions import AuthError, ServiceUnavailable

from db.schema_extractor import DEFAULT_SCHEMA_JSON_PATH
from knowledge_graph.graph_builder import DEFAULT_SEMANTIC_DIR
from knowledge_graph.graph_exporter import DEFAULT_GRAPHML_PATH, DEFAULT_JSON_PATH
from knowledge_graph.neo4j_builder import (
    SCHEMA_CONSTRAINTS_AND_INDEXES,
    migrate_graph_to_neo4j,
    prepare_migration_payload,
)
from knowledge_graph.neo4j_connection import (
    Neo4jConfig,
    Neo4jConfigError,
    Neo4jConnectionError,
    Neo4jConnectionManager,
    has_valid_neo4j_config,
    load_neo4j_config,
)
from knowledge_graph.neo4j_validator import (
    COUNT_COLUMNS_CYPHER,
    COUNT_HAS_COLUMN_CYPHER,
    COUNT_REFERENCES_CYPHER,
    COUNT_TABLES_CYPHER,
    FETCH_COLUMN_IDS_CYPHER,
    FETCH_REFERENCES_DETAILS_CYPHER,
    FETCH_TABLE_IDS_CYPHER,
    FIND_INVALID_REFERENCES_CYPHER,
    FIND_ORPHAN_COLUMNS_CYPHER,
    validate_neo4j_graph,
)


class _FakeResult:
    def __init__(self, rows: list[dict] | None = None) -> None:
        self._rows = rows or []

    def single(self):
        return self._rows[0] if self._rows else None

    def consume(self) -> None:
        return None

    def __iter__(self):
        return iter(self._rows)


class _InMemoryNeo4jGraphState:
    """Simulates Neo4j node/relationship storage with Cypher MERGE idempotency."""

    def __init__(self) -> None:
        self.constraints_and_indexes: list[str] = []
        self.tables: dict[str, dict] = {}
        self.columns: dict[str, dict] = {}
        self.has_column: dict[tuple[str, str], dict] = {}
        self.references: dict[tuple[str, str, str], dict] = {}
        self.orphan_override: list[dict] = []


class _FakeTransaction:
    def __init__(self, state: _InMemoryNeo4jGraphState) -> None:
        self._state = state

    def run(self, query: str, **params) -> _FakeResult:
        q = query.strip()
        if "MERGE (t:Table" in q:
            for row in params["tables"]:
                self._state.tables[row["id"]] = dict(row, node_type="table")
            return _FakeResult([{"processed": len(params["tables"])}])

        if "MERGE (c:Column" in q:
            for row in params["columns"]:
                self._state.columns[row["id"]] = dict(row, node_type="column")
            return _FakeResult([{"processed": len(params["columns"])}])

        if "MERGE (t)-[r:HAS_COLUMN]->(c)" in q:
            for rel in params["has_column_rels"]:
                if rel["table_id"] not in self._state.tables:
                    raise AssertionError(f"Missing Table {rel['table_id']}")
                if rel["column_id"] not in self._state.columns:
                    raise AssertionError(f"Missing Column {rel['column_id']}")
                self._state.has_column[(rel["table_id"], rel["column_id"])] = dict(rel)
            return _FakeResult([{"processed": len(params["has_column_rels"])}])

        if "MERGE (src)-[r:REFERENCES" in q:
            for rel in params["reference_rels"]:
                if rel["source_id"] not in self._state.columns:
                    raise AssertionError(f"Missing source Column {rel['source_id']}")
                if rel["target_id"] not in self._state.columns:
                    raise AssertionError(f"Missing target Column {rel['target_id']}")
                key = (rel["source_id"], rel["target_id"], rel["id"])
                self._state.references[key] = dict(rel)
            return _FakeResult([{"processed": len(params["reference_rels"])}])

        if q == COUNT_TABLES_CYPHER:
            return _FakeResult([{"count": len(self._state.tables)}])
        if q == COUNT_COLUMNS_CYPHER:
            return _FakeResult([{"count": len(self._state.columns)}])
        if q == COUNT_HAS_COLUMN_CYPHER:
            return _FakeResult([{"count": len(self._state.has_column)}])
        if q == COUNT_REFERENCES_CYPHER:
            return _FakeResult([{"count": len(self._state.references)}])
        if q == FETCH_TABLE_IDS_CYPHER:
            return _FakeResult(
                [
                    {"id": tid, "table_name": row["table_name"]}
                    for tid, row in sorted(self._state.tables.items())
                ]
            )
        if q == FETCH_COLUMN_IDS_CYPHER:
            return _FakeResult(
                [
                    {
                        "id": cid,
                        "parent_table": row["parent_table"],
                        "column_name": row["column_name"],
                    }
                    for cid, row in sorted(self._state.columns.items())
                ]
            )
        if q == FIND_ORPHAN_COLUMNS_CYPHER:
            if self._state.orphan_override:
                return _FakeResult(self._state.orphan_override)
            parent_counts = {cid: 0 for cid in self._state.columns}
            for _, cid in self._state.has_column:
                if cid in parent_counts:
                    parent_counts[cid] += 1
            return _FakeResult(
                [
                    {"id": cid, "parent_count": cnt}
                    for cid, cnt in parent_counts.items()
                    if cnt != 1
                ]
            )
        if q == FIND_INVALID_REFERENCES_CYPHER:
            invalid = [
                {"id": rel["id"]}
                for (src_id, tgt_id, _), rel in self._state.references.items()
                if src_id not in self._state.columns or tgt_id not in self._state.columns
            ]
            return _FakeResult(invalid)
        if q == FETCH_REFERENCES_DETAILS_CYPHER:
            return _FakeResult(
                [
                    dict(rel)
                    for _, rel in sorted(
                        self._state.references.items(), key=lambda item: item[1]["id"]
                    )
                ]
            )

        raise AssertionError(f"Unexpected Cypher query in test: {q}")


class _FakeSession:
    def __init__(self, state: _InMemoryNeo4jGraphState) -> None:
        self._state = state

    def run(self, query: str) -> _FakeResult:
        self._state.constraints_and_indexes.append(query.strip())
        return _FakeResult()

    def execute_write(self, work_fn):
        return work_fn(_FakeTransaction(self._state))

    def execute_read(self, work_fn):
        return work_fn(_FakeTransaction(self._state))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return None


class _FakeNeo4jDriver:
    def __init__(
        self,
        state: _InMemoryNeo4jGraphState | None = None,
        verify_error: Exception | None = None,
    ) -> None:
        self.state = state or _InMemoryNeo4jGraphState()
        self.verify_error = verify_error
        self.verified = False
        self.closed = False

    def verify_connectivity(self) -> None:
        if self.verify_error is not None:
            raise self.verify_error
        self.verified = True

    def session(self, database: str = "neo4j") -> _FakeSession:
        return _FakeSession(self.state)

    def close(self) -> None:
        self.closed = True


class Neo4jMigrationTests(unittest.TestCase):
    def test_config_validation_rejects_missing_and_placeholders_and_masks_password(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            env_file = Path(tmp_dir) / ".env"

            # Missing variables
            env_file.write_text("", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(Neo4jConfigError):
                    load_neo4j_config(env_path=env_file)

            # Placeholder URI & password
            env_file.write_text(
                "NEO4J_URI=your_aura_db_uri\n"
                "NEO4J_USERNAME=neo4j\n"
                "NEO4J_PASSWORD=your_aura_db_password\n"
                "NEO4J_DATABASE=neo4j\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(Neo4jConfigError):
                    load_neo4j_config(env_path=env_file)

            # Valid credentials (including password with '<' or '>' characters)
            secret_pw = "super-secret<test>password-123"
            env_file.write_text(
                'NEO4J_URI="neo4j+s://abc12345.databases.neo4j.io"\n'
                "NEO4J_USERNAME=neo4j\n"
                f"NEO4J_PASSWORD={secret_pw}\n"
                "NEO4J_DATABASE=neo4j\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                cfg = load_neo4j_config(env_path=env_file)
                self.assertEqual(cfg.uri, "neo4j+s://abc12345.databases.neo4j.io")
                self.assertEqual(cfg.username, "neo4j")
                self.assertEqual(cfg.database, "neo4j")
                self.assertNotIn(secret_pw, repr(cfg))

            # Stale/empty shell env vars should not block valid .env credentials
            with patch.dict(
                os.environ,
                {"NEO4J_URI": "your_aura_db_uri", "NEO4J_PASSWORD": ""},
                clear=True,
            ):
                cfg = load_neo4j_config(env_path=env_file)
                self.assertEqual(cfg.uri, "neo4j+s://abc12345.databases.neo4j.io")
                self.assertEqual(cfg.password, secret_pw)

    def test_connection_manager_verifies_connectivity_closes_driver_and_masks_errors(self) -> None:
        secret_pw = "do-not-expose-this-pw"
        cfg = Neo4jConfig(
            uri="neo4j+s://demo.databases.neo4j.io",
            username="neo4j",
            password=secret_pw,
            database="neo4j",
        )

        driver = _FakeNeo4jDriver()
        with Neo4jConnectionManager(config=cfg, driver=driver) as conn:
            self.assertTrue(driver.verified)
            self.assertFalse(driver.closed)
            self.assertIs(conn.driver, driver)
        self.assertTrue(driver.closed)

        # Auth failure closes driver and does not leak password
        auth_fail_driver = _FakeNeo4jDriver(verify_error=AuthError("bad credentials"))
        with self.assertRaises(Neo4jConnectionError) as auth_ctx:
            Neo4jConnectionManager(config=cfg, driver=auth_fail_driver)
        self.assertTrue(auth_fail_driver.closed)
        self.assertNotIn(secret_pw, str(auth_ctx.exception))

        # ServiceUnavailable closes driver and raises Neo4jConnectionError
        unavail_driver = _FakeNeo4jDriver(verify_error=ServiceUnavailable("timeout"))
        with self.assertRaises(Neo4jConnectionError):
            Neo4jConnectionManager(config=cfg, driver=unavail_driver)
        self.assertTrue(unavail_driver.closed)

    def test_ensure_ssl_ca_bundle_defaults_to_certifi_when_unset(self) -> None:
        from knowledge_graph.neo4j_connection import _ensure_ssl_ca_bundle

        with patch.dict(os.environ, {}, clear=True):
            _ensure_ssl_ca_bundle()
            self.assertTrue(os.environ.get("SSL_CERT_FILE"))
            self.assertTrue(Path(os.environ["SSL_CERT_FILE"]).exists())

    def test_payload_preparation_from_json_graphml_and_yaml_sources(self) -> None:
        for source in ("json", "graphml", "yaml", "yaml_direct"):
            payload = prepare_migration_payload(
                source=source,
                json_path=DEFAULT_JSON_PATH,
                graphml_path=DEFAULT_GRAPHML_PATH,
                semantic_dir=DEFAULT_SEMANTIC_DIR,
            )
            self.assertEqual(len(payload["tables"]), 15, f"source={source}")
            self.assertEqual(len(payload["columns"]), 105, f"source={source}")
            self.assertEqual(len(payload["has_column_rels"]), 105, f"source={source}")
            self.assertEqual(len(payload["reference_rels"]), 20, f"source={source}")

    def test_migration_creates_graph_is_idempotent_and_validates(self) -> None:
        cfg = Neo4jConfig(
            uri="neo4j+s://demo.databases.neo4j.io",
            username="neo4j",
            password="test-password",
            database="neo4j",
        )
        driver = _FakeNeo4jDriver()

        with Neo4jConnectionManager(config=cfg, driver=driver) as conn:
            # First migration pass
            counts_1 = migrate_graph_to_neo4j(conn, source="json")
            self.assertEqual(counts_1["tables_processed"], 15)
            self.assertEqual(counts_1["columns_processed"], 105)
            self.assertEqual(counts_1["has_column_processed"], 105)
            self.assertEqual(counts_1["references_processed"], 20)
            self.assertEqual(driver.state.constraints_and_indexes, SCHEMA_CONSTRAINTS_AND_INDEXES)

            summary_1 = validate_neo4j_graph(
                conn,
                schema_path=DEFAULT_SCHEMA_JSON_PATH,
                semantic_dir=DEFAULT_SEMANTIC_DIR,
            )
            self.assertEqual(summary_1["table_nodes"], 15)
            self.assertEqual(summary_1["column_nodes"], 105)
            self.assertEqual(summary_1["total_nodes"], 120)
            self.assertEqual(summary_1["has_column_relationships"], 105)
            self.assertEqual(summary_1["references_relationships"], 20)
            self.assertEqual(summary_1["total_relationships"], 125)
            self.assertEqual(
                summary_1["self_referencing_edges"],
                [("categories", "parent_category_id", "category_id")],
            )
            self.assertEqual(summary_1["multi_fk_table_pairs"], {("orders", "addresses"): 2})

            # Second migration pass (must be idempotent via MERGE, zero duplicates)
            migrate_graph_to_neo4j(conn, source="json", apply_constraints=False)
            summary_2 = validate_neo4j_graph(
                conn,
                schema_path=DEFAULT_SCHEMA_JSON_PATH,
                semantic_dir=DEFAULT_SEMANTIC_DIR,
            )
            self.assertEqual(summary_2["total_nodes"], 120)
            self.assertEqual(summary_2["total_relationships"], 125)

    def test_validator_rejects_orphan_columns(self) -> None:
        cfg = Neo4jConfig(
            uri="neo4j+s://demo.databases.neo4j.io",
            username="neo4j",
            password="test-password",
            database="neo4j",
        )
        driver = _FakeNeo4jDriver()
        with Neo4jConnectionManager(config=cfg, driver=driver) as conn:
            migrate_graph_to_neo4j(conn, source="json")
            driver.state.orphan_override = [{"id": "column:customers.email", "parent_count": 0}]
            with self.assertRaises(AssertionError):
                validate_neo4j_graph(conn)

    @unittest.skipUnless(
        has_valid_neo4j_config(),
        "Live AuraDB credentials not configured in .env; skipping live Neo4j integration test.",
    )
    def test_live_auradb_migration_and_idempotency(self) -> None:
        with Neo4jConnectionManager() as conn:
            migrate_graph_to_neo4j(conn, source="json")
            migrate_graph_to_neo4j(conn, source="json", apply_constraints=False)
            summary = validate_neo4j_graph(conn)
            self.assertEqual(summary["total_nodes"], 120)
            self.assertEqual(summary["total_relationships"], 125)


if __name__ == "__main__":
    unittest.main()

