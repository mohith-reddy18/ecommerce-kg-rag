"""Build, validate, and export local GraphML/JSON snapshots (and optionally migrate to Neo4j)."""

import argparse
import sys

from knowledge_graph.graph_builder import GraphBuildError, build_knowledge_graph
from knowledge_graph.graph_exporter import export_knowledge_graph
from knowledge_graph.graph_validator import validate_knowledge_graph


def main() -> int:
    """Build local migration exports (GraphML + JSON); optionally push to Neo4j AuraDB."""
    parser = argparse.ArgumentParser(
        description="Build Knowledge Graph exports and optionally migrate to Neo4j AuraDB."
    )
    parser.add_argument(
        "--neo4j",
        action="store_true",
        help="Also migrate and validate the graph in Neo4j AuraDB (primary backend).",
    )
    args = parser.parse_args()

    try:
        print("Building Knowledge Graph export from semantic YAML files...")
        graph = build_knowledge_graph()

        summary = validate_knowledge_graph(graph)
        print("\nLOCAL KNOWLEDGE GRAPH EXPORT VALIDATION PASSED:")
        print(f"  - Table nodes: {summary['table_nodes']}")
        print(f"  - Column nodes: {summary['column_nodes']}")
        print(f"  - Total nodes: {summary['total_nodes']}")
        print(f"  - HAS_COLUMN edges: {summary['has_column_edges']}")
        print(f"  - REFERENCES edges: {summary['references_edges']}")
        print(f"  - Total edges: {summary['total_edges']}")

        exported = export_knowledge_graph(graph)
        print("\nKNOWLEDGE GRAPH EXPORTED:")
        print(f"  - GraphML: {exported['graphml']}")
        print(f"  - JSON:    {exported['json']}")

        if args.neo4j:
            from migrate_to_neo4j import main as migrate_main

            print("\nMigrating to primary Neo4j AuraDB backend...")
            return migrate_main()

        print("\nTip: Run 'python migrate_to_neo4j.py' to migrate into Neo4j AuraDB.")
        return 0
    except (FileNotFoundError, GraphBuildError, AssertionError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
