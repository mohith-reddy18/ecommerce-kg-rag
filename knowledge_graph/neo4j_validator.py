"""Validate the migrated Knowledge Graph inside Neo4j AuraDB using Cypher queries."""

from pathlib import Path
from typing import Any

from db.schema_extractor import DEFAULT_SCHEMA_JSON_PATH
from knowledge_graph.graph_builder import DEFAULT_SEMANTIC_DIR, column_node_id, table_node_id
from knowledge_graph.neo4j_connection import Neo4jConnectionManager
from semantic_gen.validator import load_extracted_schema

COUNT_TABLES_CYPHER = "MATCH (t:Table) RETURN count(t) AS count"
COUNT_COLUMNS_CYPHER = "MATCH (c:Column) RETURN count(c) AS count"
COUNT_HAS_COLUMN_CYPHER = "MATCH (:Table)-[r:HAS_COLUMN]->(:Column) RETURN count(r) AS count"
COUNT_REFERENCES_CYPHER = "MATCH (:Column)-[r:REFERENCES]->(:Column) RETURN count(r) AS count"
FETCH_TABLE_IDS_CYPHER = "MATCH (t:Table) RETURN t.id AS id, t.table_name AS table_name ORDER BY t.id"
FETCH_COLUMN_IDS_CYPHER = (
    "MATCH (c:Column) RETURN c.id AS id, c.parent_table AS parent_table, c.column_name AS column_name "
    "ORDER BY c.id"
)
FIND_ORPHAN_COLUMNS_CYPHER = (
    "MATCH (c:Column) "
    "OPTIONAL MATCH (t:Table)-[r:HAS_COLUMN]->(c) "
    "WITH c, count(r) AS parent_count "
    "WHERE parent_count <> 1 "
    "RETURN c.id AS id, parent_count AS parent_count"
)
FIND_INVALID_REFERENCES_CYPHER = (
    "MATCH ()-[r:REFERENCES]->() "
    "WHERE NOT (startNode(r):Column AND endNode(r):Column) "
    "RETURN r.id AS id"
)
FETCH_REFERENCES_DETAILS_CYPHER = (
    "MATCH (src:Column)-[r:REFERENCES]->(tgt:Column) "
    "RETURN r.id AS id, src.id AS source_id, tgt.id AS target_id, "
    "r.source_table AS source_table, r.source_column AS source_column, "
    "r.referenced_table AS referenced_table, r.referenced_column AS referenced_column, "
    "r.on_update AS on_update, r.on_delete AS on_delete "
    "ORDER BY r.id"
)


def validate_neo4j_graph(
    conn: Neo4jConnectionManager,
    schema_path: Path | str = DEFAULT_SCHEMA_JSON_PATH,
    semantic_dir: Path | str = DEFAULT_SEMANTIC_DIR,
) -> dict[str, Any]:
    """Run Cypher validation checks verifying counts, schema alignment, and graph integrity."""
    del semantic_dir  # Kept in signature for symmetry with NetworkX validator.
    schema = load_extracted_schema(schema_path)
    expected_tables: dict[str, dict[str, Any]] = schema["tables"]

    expected_table_ids = sorted(table_node_id(name) for name in expected_tables)
    expected_column_ids = sorted(
        column_node_id(table_name, col["name"])
        for table_name, table_data in expected_tables.items()
        for col in table_data["columns"]
    )
    expected_fk_tuples = sorted(
        (
            table_name,
            fk["column"],
            fk["referenced_table"],
            fk["referenced_column"],
            fk.get("on_update", "NO ACTION"),
            fk.get("on_delete", "NO ACTION"),
        )
        for table_name, table_data in expected_tables.items()
        for fk in table_data["foreign_keys"]
    )

    def _run_validation_queries(tx: Any) -> dict[str, Any]:
        table_count = int(tx.run(COUNT_TABLES_CYPHER).single()["count"])
        column_count = int(tx.run(COUNT_COLUMNS_CYPHER).single()["count"])
        has_column_count = int(tx.run(COUNT_HAS_COLUMN_CYPHER).single()["count"])
        references_count = int(tx.run(COUNT_REFERENCES_CYPHER).single()["count"])

        table_rows = [dict(rec) for rec in tx.run(FETCH_TABLE_IDS_CYPHER)]
        column_rows = [dict(rec) for rec in tx.run(FETCH_COLUMN_IDS_CYPHER)]
        orphan_rows = [dict(rec) for rec in tx.run(FIND_ORPHAN_COLUMNS_CYPHER)]
        invalid_ref_rows = [dict(rec) for rec in tx.run(FIND_INVALID_REFERENCES_CYPHER)]
        reference_rows = [dict(rec) for rec in tx.run(FETCH_REFERENCES_DETAILS_CYPHER)]

        return {
            "table_count": table_count,
            "column_count": column_count,
            "has_column_count": has_column_count,
            "references_count": references_count,
            "table_rows": table_rows,
            "column_rows": column_rows,
            "orphan_rows": orphan_rows,
            "invalid_ref_rows": invalid_ref_rows,
            "reference_rows": reference_rows,
        }

    result = conn.execute_read(_run_validation_queries)

    if result["table_count"] != len(expected_table_ids):
        raise AssertionError(
            f"Expected {len(expected_table_ids)} Table nodes in Neo4j, found {result['table_count']}."
        )
    if result["column_count"] != len(expected_column_ids):
        raise AssertionError(
            f"Expected {len(expected_column_ids)} Column nodes in Neo4j, found {result['column_count']}."
        )

    total_nodes = result["table_count"] + result["column_count"]
    if total_nodes != 120:
        raise AssertionError(f"Expected 120 total nodes in Neo4j, found {total_nodes}.")

    if result["has_column_count"] != len(expected_column_ids):
        raise AssertionError(
            f"Expected {len(expected_column_ids)} HAS_COLUMN relationships, found {result['has_column_count']}."
        )
    if result["references_count"] != len(expected_fk_tuples):
        raise AssertionError(
            f"Expected {len(expected_fk_tuples)} REFERENCES relationships, found {result['references_count']}."
        )

    total_relationships = result["has_column_count"] + result["references_count"]
    if total_relationships != 125:
        raise AssertionError(
            f"Expected 125 total relationships in Neo4j, found {total_relationships}."
        )

    if result["orphan_rows"]:
        raise AssertionError(f"Found orphan or multi-parent Column nodes: {result['orphan_rows']}")

    if result["invalid_ref_rows"]:
        raise AssertionError(
            f"Found REFERENCES relationships with non-Column endpoints: {result['invalid_ref_rows']}"
        )

    actual_table_ids = sorted(row["id"] for row in result["table_rows"])
    if actual_table_ids != expected_table_ids:
        raise AssertionError(
            f"Neo4j Table IDs mismatch. Missing: {set(expected_table_ids) - set(actual_table_ids)}"
        )

    actual_column_ids = sorted(row["id"] for row in result["column_rows"])
    if actual_column_ids != expected_column_ids:
        raise AssertionError(
            f"Neo4j Column IDs mismatch. Missing: {set(expected_column_ids) - set(actual_column_ids)}"
        )

    actual_fk_tuples = sorted(
        (
            row["source_table"],
            row["source_column"],
            row["referenced_table"],
            row["referenced_column"],
            row["on_update"],
            row["on_delete"],
        )
        for row in result["reference_rows"]
    )
    if actual_fk_tuples != expected_fk_tuples:
        raise AssertionError(
            f"Neo4j REFERENCES mismatch.\nExpected: {expected_fk_tuples}\nActual:   {actual_fk_tuples}"
        )

    self_referencing = [
        (row["source_table"], row["source_column"], row["referenced_column"])
        for row in result["reference_rows"]
        if row["source_table"] == row["referenced_table"]
    ]
    if ("categories", "parent_category_id", "category_id") not in self_referencing:
        raise AssertionError(
            "Expected self-referencing relationship categories.parent_category_id -> categories.category_id."
        )

    pair_counts: dict[tuple[str, str], int] = {}
    for row in result["reference_rows"]:
        pair = (row["source_table"], row["referenced_table"])
        pair_counts[pair] = pair_counts.get(pair, 0) + 1
    multi_fk_pairs = {pair: count for pair, count in pair_counts.items() if count > 1}
    if multi_fk_pairs.get(("orders", "addresses"), 0) < 2:
        raise AssertionError(
            f"Expected multiple foreign keys between orders and addresses, found {multi_fk_pairs}."
        )

    return {
        "database": conn.config.database,
        "table_nodes": result["table_count"],
        "column_nodes": result["column_count"],
        "total_nodes": total_nodes,
        "has_column_relationships": result["has_column_count"],
        "references_relationships": result["references_count"],
        "total_relationships": total_relationships,
        "self_referencing_edges": self_referencing,
        "multi_fk_table_pairs": multi_fk_pairs,
    }

