"""Migrate the e-commerce schema Knowledge Graph into Neo4j AuraDB idempotently."""

import json
from pathlib import Path
from typing import Any

from knowledge_graph.graph_builder import (
    DEFAULT_SEMANTIC_DIR,
    build_knowledge_graph,
    column_node_id,
    load_semantic_yaml_files,
    table_node_id,
)
from knowledge_graph.graph_exporter import (
    DEFAULT_GRAPHML_PATH,
    DEFAULT_JSON_PATH,
    load_graph_from_graphml,
)
from knowledge_graph.neo4j_connection import Neo4jConnectionManager

SCHEMA_CONSTRAINTS_AND_INDEXES: list[str] = [
    "CREATE CONSTRAINT table_id_unique IF NOT EXISTS FOR (t:Table) REQUIRE t.id IS UNIQUE",
    "CREATE CONSTRAINT table_name_unique IF NOT EXISTS FOR (t:Table) REQUIRE t.table_name IS UNIQUE",
    "CREATE CONSTRAINT column_id_unique IF NOT EXISTS FOR (c:Column) REQUIRE c.id IS UNIQUE",
    "CREATE INDEX column_parent_table_idx IF NOT EXISTS FOR (c:Column) ON (c.parent_table)",
    "CREATE INDEX column_name_idx IF NOT EXISTS FOR (c:Column) ON (c.column_name)",
]

UPSERT_TABLES_CYPHER = """
UNWIND $tables AS row
MERGE (t:Table {id: row.id})
SET t.table_name = row.table_name,
    t.description = row.description,
    t.primary_keys = row.primary_keys,
    t.node_type = 'table'
RETURN count(t) AS processed
"""

UPSERT_COLUMNS_CYPHER = """
UNWIND $columns AS row
MERGE (c:Column {id: row.id})
SET c.column_name = row.column_name,
    c.parent_table = row.parent_table,
    c.data_type = row.data_type,
    c.description = row.description,
    c.is_primary_key = row.is_primary_key,
    c.is_foreign_key = row.is_foreign_key,
    c.not_null = row.not_null,
    c.default_value = row.default_value,
    c.node_type = 'column'
RETURN count(c) AS processed
"""

UPSERT_HAS_COLUMN_CYPHER = """
UNWIND $has_column_rels AS rel
MATCH (t:Table {id: rel.table_id})
MATCH (c:Column {id: rel.column_id})
MERGE (t)-[r:HAS_COLUMN]->(c)
SET r.edge_type = 'HAS_COLUMN',
    r.table_name = rel.table_name,
    r.column_name = rel.column_name
RETURN count(r) AS processed
"""

UPSERT_REFERENCES_CYPHER = """
UNWIND $reference_rels AS rel
MATCH (src:Column {id: rel.source_id})
MATCH (tgt:Column {id: rel.target_id})
MERGE (src)-[r:REFERENCES {id: rel.id}]->(tgt)
SET r.edge_type = 'REFERENCES',
    r.source_table = rel.source_table,
    r.source_column = rel.source_column,
    r.referenced_table = rel.referenced_table,
    r.referenced_column = rel.referenced_column,
    r.on_update = rel.on_update,
    r.on_delete = rel.on_delete,
    r.description = rel.description
RETURN count(r) AS processed
"""


def _payload_from_node_link_dict(data: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Convert a node-link graph export (from JSON) into batched Cypher parameter lists."""
    tables: list[dict[str, Any]] = []
    columns: list[dict[str, Any]] = []
    has_column_rels: list[dict[str, Any]] = []
    reference_rels: list[dict[str, Any]] = []

    for node in data.get("nodes", []):
        node_id = str(node["id"])
        node_type = node.get("node_type")
        if node_type == "table":
            tables.append(
                {
                    "id": node_id,
                    "table_name": str(node["table_name"]),
                    "description": str(node["description"]),
                    "primary_keys": str(node.get("primary_keys", "")),
                }
            )
        elif node_type == "column":
            columns.append(
                {
                    "id": node_id,
                    "column_name": str(node["column_name"]),
                    "parent_table": str(node["parent_table"]),
                    "data_type": str(node["data_type"]),
                    "description": str(node["description"]),
                    "is_primary_key": bool(node.get("is_primary_key", False)),
                    "is_foreign_key": bool(node.get("is_foreign_key", False)),
                    "not_null": bool(node.get("not_null", False)),
                    "default_value": str(node.get("default_value", "")),
                }
            )

    edge_items = data.get("edges") or data.get("links") or []
    for edge in edge_items:
        edge_type = edge.get("edge_type")
        if edge_type == "HAS_COLUMN":
            has_column_rels.append(
                {
                    "table_id": str(edge["source"]),
                    "column_id": str(edge["target"]),
                    "table_name": str(edge["table_name"]),
                    "column_name": str(edge["column_name"]),
                }
            )
        elif edge_type == "REFERENCES":
            src_t = str(edge["source_table"])
            src_c = str(edge["source_column"])
            ref_t = str(edge["referenced_table"])
            ref_c = str(edge["referenced_column"])
            rel_id = f"REFERENCES:{src_t}.{src_c}->{ref_t}.{ref_c}"
            reference_rels.append(
                {
                    "id": rel_id,
                    "source_id": str(edge["source"]),
                    "target_id": str(edge["target"]),
                    "source_table": src_t,
                    "source_column": src_c,
                    "referenced_table": ref_t,
                    "referenced_column": ref_c,
                    "on_update": str(edge.get("on_update", "NO ACTION")),
                    "on_delete": str(edge.get("on_delete", "NO ACTION")),
                    "description": str(edge.get("description", "")),
                }
            )

    return {
        "tables": sorted(tables, key=lambda x: x["id"]),
        "columns": sorted(columns, key=lambda x: x["id"]),
        "has_column_rels": sorted(has_column_rels, key=lambda x: (x["table_id"], x["column_id"])),
        "reference_rels": sorted(reference_rels, key=lambda x: x["id"]),
    }


def _payload_from_semantic_yaml(semantic_dir: Path | str) -> dict[str, list[dict[str, Any]]]:
    """Build batched Cypher parameter lists directly from semantic/*.yaml files."""
    tables_data = load_semantic_yaml_files(semantic_dir)
    tables: list[dict[str, Any]] = []
    columns: list[dict[str, Any]] = []
    has_column_rels: list[dict[str, Any]] = []
    reference_rels: list[dict[str, Any]] = []

    for table_name, table_data in tables_data.items():
        t_id = table_node_id(table_name)
        primary_keys = [str(pk) for pk in table_data.get("primary_keys", [])]
        fk_columns = {
            str(fk["column"])
            for fk in table_data.get("foreign_keys", [])
            if isinstance(fk, dict) and "column" in fk
        }

        tables.append(
            {
                "id": t_id,
                "table_name": table_name,
                "description": table_data["table_description"].strip(),
                "primary_keys": ", ".join(primary_keys),
            }
        )

        for col in table_data["columns"]:
            col_name = col["name"].strip()
            c_id = column_node_id(table_name, col_name)
            default_val = col.get("default_value")
            columns.append(
                {
                    "id": c_id,
                    "column_name": col_name,
                    "parent_table": table_name,
                    "data_type": col["type"].strip(),
                    "description": col["description"].strip(),
                    "is_primary_key": bool(col.get("is_primary_key", col_name in primary_keys)),
                    "is_foreign_key": col_name in fk_columns,
                    "not_null": bool(col.get("not_null", False)),
                    "default_value": "" if default_val is None else str(default_val),
                }
            )
            has_column_rels.append(
                {
                    "table_id": t_id,
                    "column_id": c_id,
                    "table_name": table_name,
                    "column_name": col_name,
                }
            )

        rel_descriptions: dict[tuple[str, str, str], str] = {}
        for rel in table_data.get("relationships", []) or []:
            if isinstance(rel, dict):
                key = (
                    str(rel.get("source_column", "")),
                    str(rel.get("referenced_table", "")),
                    str(rel.get("referenced_column", "")),
                )
                desc = rel.get("description")
                if isinstance(desc, str) and desc.strip():
                    rel_descriptions[key] = desc.strip()

        for fk in table_data["foreign_keys"]:
            src_col = fk["column"].strip()
            ref_table = fk["referenced_table"].strip()
            ref_col = fk["referenced_column"].strip()
            src_id = column_node_id(table_name, src_col)
            tgt_id = column_node_id(ref_table, ref_col)
            rel_id = f"REFERENCES:{table_name}.{src_col}->{ref_table}.{ref_col}"
            reference_rels.append(
                {
                    "id": rel_id,
                    "source_id": src_id,
                    "target_id": tgt_id,
                    "source_table": table_name,
                    "source_column": src_col,
                    "referenced_table": ref_table,
                    "referenced_column": ref_col,
                    "on_update": str(fk.get("on_update", "NO ACTION")),
                    "on_delete": str(fk.get("on_delete", "NO ACTION")),
                    "description": rel_descriptions.get(
                        (src_col, ref_table, ref_col),
                        f"{table_name}.{src_col} references {ref_table}.{ref_col}.",
                    ),
                }
            )

    return {
        "tables": sorted(tables, key=lambda x: x["id"]),
        "columns": sorted(columns, key=lambda x: x["id"]),
        "has_column_rels": sorted(has_column_rels, key=lambda x: (x["table_id"], x["column_id"])),
        "reference_rels": sorted(reference_rels, key=lambda x: x["id"]),
    }


def prepare_migration_payload(
    source: str = "json",
    json_path: Path | str = DEFAULT_JSON_PATH,
    graphml_path: Path | str = DEFAULT_GRAPHML_PATH,
    semantic_dir: Path | str = DEFAULT_SEMANTIC_DIR,
) -> dict[str, list[dict[str, Any]]]:
    """Load validated graph entities and relationships from JSON, GraphML, or semantic YAML."""
    normalized = source.strip().lower()

    if normalized == "json":
        path = Path(json_path)
        if path.exists():
            with path.open("r", encoding="utf-8") as handle:
                return _payload_from_node_link_dict(json.load(handle))
        # Fall back cleanly to GraphML or semantic YAML if JSON isn't present.
        normalized = "graphml" if Path(graphml_path).exists() else "yaml"

    if normalized == "graphml":
        import networkx as nx

        graph = load_graph_from_graphml(graphml_path)
        return _payload_from_node_link_dict(nx.node_link_data(graph))

    if normalized == "yaml":
        # Reuse GraphBuilder validation when loading from semantic/*.yaml.
        import networkx as nx

        graph = build_knowledge_graph(semantic_dir)
        return _payload_from_node_link_dict(nx.node_link_data(graph))

    if normalized == "yaml_direct":
        return _payload_from_semantic_yaml(semantic_dir)

    raise ValueError(
        f"Unsupported migration source '{source}'. Expected 'json', 'graphml', or 'yaml'."
    )


def ensure_neo4j_constraints(conn: Neo4jConnectionManager) -> None:
    """Create unique constraints and lookup indexes in Neo4j AuraDB (idempotent)."""
    for ddl in SCHEMA_CONSTRAINTS_AND_INDEXES:
        conn.run_schema_statement(ddl)


def migrate_graph_to_neo4j(
    conn: Neo4jConnectionManager,
    payload: dict[str, list[dict[str, Any]]] | None = None,
    source: str = "json",
    json_path: Path | str = DEFAULT_JSON_PATH,
    graphml_path: Path | str = DEFAULT_GRAPHML_PATH,
    semantic_dir: Path | str = DEFAULT_SEMANTIC_DIR,
    apply_constraints: bool = True,
) -> dict[str, int]:
    """Migrate all table nodes, column nodes, HAS_COLUMN, and REFERENCES edges to Neo4j via MERGE."""
    data = payload or prepare_migration_payload(
        source=source,
        json_path=json_path,
        graphml_path=graphml_path,
        semantic_dir=semantic_dir,
    )

    if apply_constraints:
        ensure_neo4j_constraints(conn)

    def _upsert_all(tx: Any) -> dict[str, int]:
        tables_res = tx.run(UPSERT_TABLES_CYPHER, tables=data["tables"]).single()
        cols_res = tx.run(UPSERT_COLUMNS_CYPHER, columns=data["columns"]).single()
        has_col_res = tx.run(
            UPSERT_HAS_COLUMN_CYPHER,
            has_column_rels=data["has_column_rels"],
        ).single()
        refs_res = tx.run(
            UPSERT_REFERENCES_CYPHER,
            reference_rels=data["reference_rels"],
        ).single()

        return {
            "tables_processed": int(tables_res["processed"]),
            "columns_processed": int(cols_res["processed"]),
            "has_column_processed": int(has_col_res["processed"]),
            "references_processed": int(refs_res["processed"]),
        }

    return conn.execute_write(_upsert_all)

