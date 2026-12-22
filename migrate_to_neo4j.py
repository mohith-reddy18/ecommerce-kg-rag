"""Migrate and validate the e-commerce Knowledge Graph in Neo4j AuraDB."""

import argparse
import sys

from knowledge_graph.neo4j_builder import migrate_graph_to_neo4j, prepare_migration_payload
from knowledge_graph.neo4j_connection import (
    Neo4jConfigError,
    Neo4jConnectionError,
    Neo4jConnectionManager,
)
from knowledge_graph.neo4j_validator import validate_neo4j_graph


def main() -> int:
    """Connect to Neo4j AuraDB, run idempotent MERGE migration, and validate via Cypher."""
    parser = argparse.ArgumentParser(
        description="Migrate the e-commerce Knowledge Graph to Neo4j AuraDB."
    )
    parser.add_argument(
        "--source",
        choices=("json", "graphml", "yaml", "yaml_direct"),
        default="json",
        help="Migration source (default: json, falling back to graphml/yaml if missing).",
    )
    parser.add_argument(
        "--skip-idempotency-check",
        action="store_true",
        help="Skip running the second MERGE pass that verifies zero duplicates.",
    )
    args = parser.parse_args()

    try:
        print(f"1. Preparing Knowledge Graph migration payload (source={args.source})...")
        payload = prepare_migration_payload(source=args.source)
        print(
            f"   Prepared {len(payload['tables'])} Table nodes, "
            f"{len(payload['columns'])} Column nodes, "
            f"{len(payload['has_column_rels'])} HAS_COLUMN edges, and "
            f"{len(payload['reference_rels'])} REFERENCES edges."
        )

        print("2. Connecting to Neo4j AuraDB and verifying connectivity...")
        with Neo4jConnectionManager() as conn:
            print(f"   Connected to '{conn.config.uri}' (database='{conn.config.database}').")

            print("3. Running Neo4j migration (Pass 1)...")
            pass1 = migrate_graph_to_neo4j(conn, payload=payload)
            print(f"   Pass 1 processed: {pass1}")

            summary1 = validate_neo4j_graph(conn)
            print("   Validation after Pass 1 passed.")

            if not args.skip_idempotency_check:
                print("4. Re-running Neo4j migration (Pass 2) to verify idempotency...")
                pass2 = migrate_graph_to_neo4j(conn, payload=payload, apply_constraints=False)
                print(f"   Pass 2 processed: {pass2}")

                summary2 = validate_neo4j_graph(conn)
                summary = summary2
                print("   Idempotency verified: zero duplicate nodes or relationships.")
            else:
                summary = summary1

        print("\nNEO4J AURADB MIGRATION & VALIDATION PASSED:")
        print(f"  - Database:                {summary['database']}")
        print(f"  - Table nodes:             {summary['table_nodes']}")
        print(f"  - Column nodes:            {summary['column_nodes']}")
        print(f"  - Total nodes:             {summary['total_nodes']}")
        print(f"  - HAS_COLUMN edges:        {summary['has_column_relationships']}")
        print(f"  - REFERENCES edges:        {summary['references_relationships']}")
        print(f"  - Total relationships:     {summary['total_relationships']}")
        print(f"  - Self-referencing FKs:    {summary['self_referencing_edges']}")
        print(f"  - Multi-FK table pairs:    {summary['multi_fk_table_pairs']}")
        return 0
    except (
        Neo4jConfigError,
        Neo4jConnectionError,
        FileNotFoundError,
        ValueError,
        AssertionError,
    ) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

