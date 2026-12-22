"""Knowledge Graph package: Neo4j AuraDB primary backend with legacy NetworkX migration helpers."""

from knowledge_graph.graph_builder import (
    DEFAULT_SEMANTIC_DIR,
    GraphBuildError,
    build_knowledge_graph,
    column_node_id,
    load_semantic_yaml_files,
    table_node_id,
)
from knowledge_graph.graph_exporter import (
    DEFAULT_GRAPH_DIR,
    DEFAULT_GRAPHML_PATH,
    DEFAULT_JSON_PATH,
    export_graph_to_graphml,
    export_graph_to_json,
    export_knowledge_graph,
    load_graph_from_graphml,
    load_graph_from_json,
)
from knowledge_graph.graph_validator import validate_knowledge_graph
from knowledge_graph.neo4j_builder import (
    SCHEMA_CONSTRAINTS_AND_INDEXES,
    ensure_neo4j_constraints,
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
from knowledge_graph.neo4j_validator import validate_neo4j_graph

__all__ = [
    # Primary Neo4j AuraDB Knowledge Graph backend
    "Neo4jConfig",
    "Neo4jConfigError",
    "Neo4jConnectionError",
    "Neo4jConnectionManager",
    "SCHEMA_CONSTRAINTS_AND_INDEXES",
    "ensure_neo4j_constraints",
    "has_valid_neo4j_config",
    "load_neo4j_config",
    "migrate_graph_to_neo4j",
    "prepare_migration_payload",
    "validate_neo4j_graph",
    # Shared identifiers & migration compatibility helpers
    "DEFAULT_SEMANTIC_DIR",
    "DEFAULT_GRAPH_DIR",
    "DEFAULT_GRAPHML_PATH",
    "DEFAULT_JSON_PATH",
    "GraphBuildError",
    "table_node_id",
    "column_node_id",
    "load_semantic_yaml_files",
    "build_knowledge_graph",
    "validate_knowledge_graph",
    "export_graph_to_graphml",
    "export_graph_to_json",
    "export_knowledge_graph",
    "load_graph_from_graphml",
    "load_graph_from_json",
]
