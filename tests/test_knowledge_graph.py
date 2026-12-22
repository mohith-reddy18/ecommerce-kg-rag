"""Unit tests for Phase 2 Part 4: NetworkX Knowledge Graph construction, validation, and export."""

import shutil
import tempfile
import unittest
from pathlib import Path

import networkx as nx

from db.schema_extractor import DEFAULT_SCHEMA_JSON_PATH
from knowledge_graph.graph_builder import (
    DEFAULT_SEMANTIC_DIR,
    GraphBuildError,
    build_knowledge_graph,
    column_node_id,
    table_node_id,
)
from knowledge_graph.graph_exporter import (
    export_graph_to_graphml,
    export_graph_to_json,
    load_graph_from_graphml,
    load_graph_from_json,
)
from knowledge_graph.graph_validator import validate_knowledge_graph


class KnowledgeGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.graph = build_knowledge_graph(DEFAULT_SEMANTIC_DIR)

    def test_graph_type_and_exact_counts(self) -> None:
        self.assertIsInstance(self.graph, nx.MultiDiGraph)

        table_nodes = [
            n for n, d in self.graph.nodes(data=True) if d.get("node_type") == "table"
        ]
        column_nodes = [
            n for n, d in self.graph.nodes(data=True) if d.get("node_type") == "column"
        ]
        has_column_edges = [
            e for e in self.graph.edges(data=True) if e[2].get("edge_type") == "HAS_COLUMN"
        ]
        ref_edges = [
            e for e in self.graph.edges(data=True) if e[2].get("edge_type") == "REFERENCES"
        ]

        self.assertEqual(len(table_nodes), 15)
        self.assertEqual(len(column_nodes), 105)
        self.assertEqual(self.graph.number_of_nodes(), 120)
        self.assertEqual(len(has_column_edges), 105)
        self.assertEqual(len(ref_edges), 20)
        self.assertEqual(self.graph.number_of_edges(), 125)

    def test_node_attributes_and_has_column_relationships(self) -> None:
        customers_node = table_node_id("customers")
        self.assertIn(customers_node, self.graph)
        self.assertEqual(self.graph.nodes[customers_node]["node_type"], "table")
        self.assertEqual(self.graph.nodes[customers_node]["table_name"], "customers")
        self.assertTrue(self.graph.nodes[customers_node]["description"])

        customer_pk_node = column_node_id("customers", "customer_id")
        self.assertIn(customer_pk_node, self.graph)
        pk_attrs = self.graph.nodes[customer_pk_node]
        self.assertEqual(pk_attrs["node_type"], "column")
        self.assertEqual(pk_attrs["parent_table"], "customers")
        self.assertEqual(pk_attrs["data_type"], "INTEGER")
        self.assertTrue(pk_attrs["is_primary_key"])
        self.assertFalse(pk_attrs["is_foreign_key"])
        self.assertTrue(pk_attrs["description"])

        out_targets = {
            v
            for _, v, d in self.graph.out_edges(customers_node, data=True)
            if d.get("edge_type") == "HAS_COLUMN"
        }
        self.assertIn(customer_pk_node, out_targets)
        self.assertEqual(len(out_targets), 7)

    def test_references_self_referencing_and_multiple_foreign_keys(self) -> None:
        # Self-referencing relationship: categories.parent_category_id -> categories.category_id
        cat_parent = column_node_id("categories", "parent_category_id")
        cat_pk = column_node_id("categories", "category_id")
        self.assertTrue(self.graph.nodes[cat_parent]["is_foreign_key"])
        cat_refs = [
            d
            for _, v, d in self.graph.out_edges(cat_parent, data=True)
            if d.get("edge_type") == "REFERENCES" and v == cat_pk
        ]
        self.assertEqual(len(cat_refs), 1)
        self.assertEqual(cat_refs[0]["source_table"], "categories")
        self.assertEqual(cat_refs[0]["referenced_table"], "categories")
        self.assertEqual(cat_refs[0]["on_delete"], "SET NULL")

        # Multiple foreign keys between the same pair of tables: orders -> addresses
        billing_col = column_node_id("orders", "billing_address_id")
        shipping_col = column_node_id("orders", "shipping_address_id")
        addr_pk = column_node_id("addresses", "address_id")

        billing_refs = [
            d
            for _, v, d in self.graph.out_edges(billing_col, data=True)
            if d.get("edge_type") == "REFERENCES" and v == addr_pk
        ]
        shipping_refs = [
            d
            for _, v, d in self.graph.out_edges(shipping_col, data=True)
            if d.get("edge_type") == "REFERENCES" and v == addr_pk
        ]
        self.assertEqual(len(billing_refs), 1)
        self.assertEqual(len(shipping_refs), 1)

    def test_validate_knowledge_graph_against_extracted_schema(self) -> None:
        summary = validate_knowledge_graph(
            self.graph,
            schema_path=DEFAULT_SCHEMA_JSON_PATH,
            semantic_dir=DEFAULT_SEMANTIC_DIR,
        )
        self.assertEqual(summary["table_nodes"], 15)
        self.assertEqual(summary["column_nodes"], 105)
        self.assertEqual(summary["total_nodes"], 120)
        self.assertEqual(summary["has_column_edges"], 105)
        self.assertEqual(summary["references_edges"], 20)
        self.assertEqual(summary["total_edges"], 125)
        self.assertEqual(
            summary["self_referencing_edges"],
            [("categories", "parent_category_id", "category_id")],
        )
        self.assertEqual(summary["multi_fk_table_pairs"], {("orders", "addresses"): 2})

    def test_export_and_reload_graphml_and_json_preserve_full_graph(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            graphml_file = export_graph_to_graphml(self.graph, tmp_path / "kg.graphml")
            json_file = export_graph_to_json(self.graph, tmp_path / "kg.json")

            reloaded_graphml = load_graph_from_graphml(graphml_file)
            reloaded_json = load_graph_from_json(json_file)

            graphml_summary = validate_knowledge_graph(
                reloaded_graphml,
                schema_path=DEFAULT_SCHEMA_JSON_PATH,
                semantic_dir=DEFAULT_SEMANTIC_DIR,
            )
            json_summary = validate_knowledge_graph(
                reloaded_json,
                schema_path=DEFAULT_SCHEMA_JSON_PATH,
                semantic_dir=DEFAULT_SEMANTIC_DIR,
            )

            self.assertEqual(graphml_summary["total_nodes"], 120)
            self.assertEqual(graphml_summary["total_edges"], 125)
            self.assertEqual(json_summary["total_nodes"], 120)
            self.assertEqual(json_summary["total_edges"], 125)

    def test_missing_directory_and_malformed_yaml_raise_clear_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            # Missing directory
            with self.assertRaises(FileNotFoundError):
                build_knowledge_graph(tmp_path / "does_not_exist")

            # Empty directory
            empty_dir = tmp_path / "empty_semantic"
            empty_dir.mkdir()
            with self.assertRaises(GraphBuildError):
                build_knowledge_graph(empty_dir)

            # Malformed YAML syntax
            bad_yaml_dir = tmp_path / "bad_semantic"
            bad_yaml_dir.mkdir()
            (bad_yaml_dir / "customers.yaml").write_text("table_name: customers\nbad: [", encoding="utf-8")
            with self.assertRaises(GraphBuildError):
                build_knowledge_graph(bad_yaml_dir)

            # Missing referenced table/column from foreign key
            broken_fk_dir = tmp_path / "broken_fk"
            shutil.copytree(DEFAULT_SEMANTIC_DIR, broken_fk_dir)
            (broken_fk_dir / "customers.yaml").unlink()
            with self.assertRaises(GraphBuildError):
                build_knowledge_graph(broken_fk_dir)

    def test_validator_handles_pg_sqlite_type_equivalences_and_rejects_mismatches(self) -> None:
        import copy
        import json

        with open(DEFAULT_SCHEMA_JSON_PATH, "r", encoding="utf-8") as handle:
            base_schema = json.load(handle)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            # 1. Legitimate PostgreSQL type variations match SQLite YAML cleanly.
            pg_varied = copy.deepcopy(base_schema)
            for col in pg_varied["tables"]["orders"]["columns"]:
                if col["name"] == "total_amount":
                    col["type"] = "NUMERIC(12, 2)"
                elif col["name"] == "status":
                    col["type"] = "VARCHAR(64)"
                elif col["name"] == "order_date":
                    col["type"] = "TIMESTAMPTZ"
            varied_path = tmp_path / "pg_varied.json"
            varied_path.write_text(json.dumps(pg_varied), encoding="utf-8")
            summary = validate_knowledge_graph(
                self.graph, schema_path=varied_path, semantic_dir=DEFAULT_SEMANTIC_DIR
            )
            self.assertEqual(summary["column_nodes"], 105)

            # 2. Genuinely incompatible column type must fail loudly.
            bad_type = copy.deepcopy(base_schema)
            for col in bad_type["tables"]["customers"]["columns"]:
                if col["name"] == "customer_id":
                    col["type"] = "TEXT"
            bad_type_path = tmp_path / "bad_type.json"
            bad_type_path.write_text(json.dumps(bad_type), encoding="utf-8")
            with self.assertRaises(AssertionError) as ctx:
                validate_knowledge_graph(
                    self.graph, schema_path=bad_type_path, semantic_dir=DEFAULT_SEMANTIC_DIR
                )
            self.assertIn("incompatible data_type", str(ctx.exception))

            # 3. Missing column node must fail loudly.
            broken_graph = copy.deepcopy(self.graph)
            broken_graph.remove_node(column_node_id("customers", "email"))
            with self.assertRaises(AssertionError):
                validate_knowledge_graph(
                    broken_graph,
                    schema_path=DEFAULT_SCHEMA_JSON_PATH,
                    semantic_dir=DEFAULT_SEMANTIC_DIR,
                )


if __name__ == "__main__":
    unittest.main()

