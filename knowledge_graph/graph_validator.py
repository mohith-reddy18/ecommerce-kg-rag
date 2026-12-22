"""Validate the Knowledge Graph against extracted SQLite schema and semantic YAML files."""

from pathlib import Path
from typing import Any

import networkx as nx

from db.schema_extractor import DEFAULT_SCHEMA_JSON_PATH
from db.type_compatibility import are_types_compatible, normalize_db_type
from knowledge_graph.graph_builder import (
    DEFAULT_SEMANTIC_DIR,
    column_node_id,
    load_semantic_yaml_files,
    table_node_id,
)
from semantic_gen.validator import load_extracted_schema


def validate_knowledge_graph(
    graph: nx.MultiDiGraph,
    schema_path: Path | str = DEFAULT_SCHEMA_JSON_PATH,
    semantic_dir: Path | str = DEFAULT_SEMANTIC_DIR,
) -> dict[str, Any]:
    """Verify graph counts, node/edge attributes, relationships, and metadata fidelity."""
    if not isinstance(graph, nx.MultiDiGraph):
        raise AssertionError(
            f"Expected networkx.MultiDiGraph, got {type(graph).__name__}."
        )

    schema = load_extracted_schema(schema_path)
    expected_tables: dict[str, dict[str, Any]] = schema["tables"]
    semantic_tables = load_semantic_yaml_files(semantic_dir)

    table_nodes = [
        node for node, attrs in graph.nodes(data=True) if attrs.get("node_type") == "table"
    ]
    column_nodes = [
        node for node, attrs in graph.nodes(data=True) if attrs.get("node_type") == "column"
    ]

    # Ensure every node has a valid node_type.
    unknown_nodes = [
        node
        for node, attrs in graph.nodes(data=True)
        if attrs.get("node_type") not in ("table", "column")
    ]
    if unknown_nodes:
        raise AssertionError(f"Found nodes with invalid node_type: {unknown_nodes}")

    has_column_edges = [
        (u, v, k, d)
        for u, v, k, d in graph.edges(keys=True, data=True)
        if d.get("edge_type") == "HAS_COLUMN"
    ]
    reference_edges = [
        (u, v, k, d)
        for u, v, k, d in graph.edges(keys=True, data=True)
        if d.get("edge_type") == "REFERENCES"
    ]
    unknown_edges = [
        (u, v, k, d)
        for u, v, k, d in graph.edges(keys=True, data=True)
        if d.get("edge_type") not in ("HAS_COLUMN", "REFERENCES")
    ]
    if unknown_edges:
        raise AssertionError(f"Found edges with invalid edge_type: {unknown_edges}")

    expected_table_count = len(expected_tables)
    expected_column_count = sum(len(t["columns"]) for t in expected_tables.values())
    expected_fk_count = sum(len(t["foreign_keys"]) for t in expected_tables.values())

    if len(table_nodes) != expected_table_count:
        raise AssertionError(
            f"Expected {expected_table_count} table nodes, found {len(table_nodes)}."
        )
    if len(column_nodes) != expected_column_count:
        raise AssertionError(
            f"Expected {expected_column_count} column nodes, found {len(column_nodes)}."
        )
    if graph.number_of_nodes() != expected_table_count + expected_column_count:
        raise AssertionError(
            f"Expected {expected_table_count + expected_column_count} total nodes, "
            f"found {graph.number_of_nodes()}."
        )
    if len(has_column_edges) != expected_column_count:
        raise AssertionError(
            f"Expected {expected_column_count} HAS_COLUMN edges, found {len(has_column_edges)}."
        )
    if len(reference_edges) != expected_fk_count:
        raise AssertionError(
            f"Expected {expected_fk_count} REFERENCES edges, found {len(reference_edges)}."
        )
    if graph.number_of_edges() != expected_column_count + expected_fk_count:
        raise AssertionError(
            f"Expected {expected_column_count + expected_fk_count} total edges, "
            f"found {graph.number_of_edges()}."
        )

    # Compare every table node, column node, and HAS_COLUMN edge against source metadata.
    expected_col_ids: set[str] = set()
    for table_name, schema_table in expected_tables.items():
        if table_name not in semantic_tables:
            raise AssertionError(f"Semantic YAML missing for table '{table_name}'.")
        sem_table = semantic_tables[table_name]
        sem_cols_by_name = {c["name"]: c for c in sem_table["columns"]}
        fk_col_names = {fk["column"] for fk in schema_table["foreign_keys"]}

        t_id = table_node_id(table_name)
        if t_id not in graph:
            raise AssertionError(f"Missing table node '{t_id}'.")

        t_attrs = graph.nodes[t_id]
        if t_attrs.get("table_name") != table_name:
            raise AssertionError(f"Table node '{t_id}' has mismatched table_name.")
        if t_attrs.get("description") != sem_table["table_description"].strip():
            raise AssertionError(f"Table node '{t_id}' description does not match YAML.")

        expected_pk_str = ", ".join(schema_table["primary_keys"])
        if t_attrs.get("primary_keys") != expected_pk_str:
            raise AssertionError(
                f"Table node '{t_id}' primary_keys '{t_attrs.get('primary_keys')}' != '{expected_pk_str}'."
            )

        table_out_has_cols = {
            v
            for _, v, d in graph.out_edges(t_id, data=True)
            if d.get("edge_type") == "HAS_COLUMN"
        }
        expected_table_col_ids = {
            column_node_id(table_name, col["name"]) for col in schema_table["columns"]
        }
        if table_out_has_cols != expected_table_col_ids:
            raise AssertionError(
                f"HAS_COLUMN mismatch for '{t_id}'. Expected {sorted(expected_table_col_ids)}, "
                f"got {sorted(table_out_has_cols)}."
            )

        for col in schema_table["columns"]:
            col_name = col["name"]
            c_id = column_node_id(table_name, col_name)
            expected_col_ids.add(c_id)
            if c_id not in graph:
                raise AssertionError(f"Missing column node '{c_id}'.")

            c_attrs = graph.nodes[c_id]
            sem_col = sem_cols_by_name[col_name]
            if c_attrs.get("column_name") != col_name:
                raise AssertionError(f"Column node '{c_id}' has wrong column_name.")
            if c_attrs.get("parent_table") != table_name:
                raise AssertionError(f"Column node '{c_id}' has wrong parent_table.")
            actual_type = c_attrs.get("data_type")
            expected_type = col["type"]
            if not are_types_compatible(expected_type, actual_type):
                raise AssertionError(
                    f"Column node '{c_id}' has incompatible data_type '{actual_type}' "
                    f"(normalized='{normalize_db_type(actual_type)}') for schema type "
                    f"'{expected_type}' (normalized='{normalize_db_type(expected_type)}')."
                )
            if bool(c_attrs.get("is_primary_key")) != bool(col["is_primary_key"]):
                raise AssertionError(f"Column node '{c_id}' has wrong is_primary_key.")
            if bool(c_attrs.get("is_foreign_key")) != (col_name in fk_col_names):
                raise AssertionError(f"Column node '{c_id}' has wrong is_foreign_key.")
            if c_attrs.get("description") != sem_col["description"].strip():
                raise AssertionError(f"Column node '{c_id}' description does not match YAML.")

    # Verify no orphan columns and every column belongs to exactly one table.
    if set(column_nodes) != expected_col_ids:
        raise AssertionError(
            f"Column node set mismatch. Extra: {set(column_nodes) - expected_col_ids}, "
            f"Missing: {expected_col_ids - set(column_nodes)}."
        )

    for c_id in column_nodes:
        incoming_has_col = [
            u
            for u, _, d in graph.in_edges(c_id, data=True)
            if d.get("edge_type") == "HAS_COLUMN"
        ]
        if len(incoming_has_col) != 1:
            raise AssertionError(
                f"Column node '{c_id}' must belong to exactly 1 table, found {incoming_has_col}."
            )
        expected_parent_node = table_node_id(graph.nodes[c_id]["parent_table"])
        if incoming_has_col[0] != expected_parent_node:
            raise AssertionError(
                f"Column node '{c_id}' parent edge comes from '{incoming_has_col[0]}', "
                f"expected '{expected_parent_node}'."
            )

    # Verify all 20 REFERENCES edges match exact SQLite FK definitions.
    expected_fk_tuples: list[tuple[str, str, str, str, str, str]] = []
    for table_name, schema_table in expected_tables.items():
        for fk in schema_table["foreign_keys"]:
            expected_fk_tuples.append(
                (
                    table_name,
                    fk["column"],
                    fk["referenced_table"],
                    fk["referenced_column"],
                    fk.get("on_update", "NO ACTION"),
                    fk.get("on_delete", "NO ACTION"),
                )
            )

    actual_fk_tuples: list[tuple[str, str, str, str, str, str]] = []
    self_referencing_edges: list[tuple[str, str, str]] = []
    table_pair_counts: dict[tuple[str, str], int] = {}

    for u, v, _, d in reference_edges:
        if u not in graph or v not in graph:
            raise AssertionError(f"REFERENCES edge ({u} -> {v}) has missing endpoint.")
        if graph.nodes[u].get("node_type") != "column" or graph.nodes[v].get("node_type") != "column":
            raise AssertionError(f"REFERENCES edge ({u} -> {v}) must connect column nodes.")
        if not isinstance(d.get("description"), str) or not d["description"].strip():
            raise AssertionError(f"REFERENCES edge ({u} -> {v}) is missing description.")

        src_t = d["source_table"]
        src_c = d["source_column"]
        ref_t = d["referenced_table"]
        ref_c = d["referenced_column"]
        if u != column_node_id(src_t, src_c) or v != column_node_id(ref_t, ref_c):
            raise AssertionError(
                f"REFERENCES edge endpoints ({u} -> {v}) do not match attributes "
                f"({src_t}.{src_c} -> {ref_t}.{ref_c})."
            )

        actual_fk_tuples.append(
            (src_t, src_c, ref_t, ref_c, d["on_update"], d["on_delete"])
        )
        if src_t == ref_t:
            self_referencing_edges.append((src_t, src_c, ref_c))
        table_pair_counts[(src_t, ref_t)] = table_pair_counts.get((src_t, ref_t), 0) + 1

    if sorted(actual_fk_tuples) != sorted(expected_fk_tuples):
        raise AssertionError(
            f"REFERENCES edges mismatch.\nExpected: {sorted(expected_fk_tuples)}\n"
            f"Actual:   {sorted(actual_fk_tuples)}"
        )

    multi_fk_pairs = {pair: count for pair, count in table_pair_counts.items() if count > 1}

    return {
        "table_nodes": len(table_nodes),
        "column_nodes": len(column_nodes),
        "total_nodes": graph.number_of_nodes(),
        "has_column_edges": len(has_column_edges),
        "references_edges": len(reference_edges),
        "total_edges": graph.number_of_edges(),
        "self_referencing_edges": self_referencing_edges,
        "multi_fk_table_pairs": multi_fk_pairs,
    }

