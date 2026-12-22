"""Build Neo4j-ready schema documents from semantic YAML files and the Knowledge Graph."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx

from db.connection import PROJECT_ROOT
from knowledge_graph.graph_builder import (
    DEFAULT_SEMANTIC_DIR,
    GraphBuildError,
    column_node_id,
    load_semantic_yaml_files,
    table_node_id,
)
from knowledge_graph.graph_exporter import DEFAULT_GRAPHML_PATH, load_graph_from_graphml

MetadataScalar = str | int | float | bool


class DocumentBuildError(ValueError):
    """Raised when semantic YAML or graph metadata cannot produce valid embedding documents."""


@dataclass(frozen=True)
class SchemaDocument:
    """Single table or column semantic document ready for embedding and Neo4j storage."""

    doc_id: str
    text: str
    metadata: dict[str, MetadataScalar]


def _validate_document_metadata(doc_id: str, metadata: dict[str, Any]) -> dict[str, MetadataScalar]:
    """Ensure every metadata value uses a primitive scalar type (no None/list/dict)."""
    cleaned: dict[str, MetadataScalar] = {}
    for key, value in metadata.items():
        if not isinstance(value, (str, int, float, bool)):
            raise DocumentBuildError(
                f"Document '{doc_id}' metadata key '{key}' has unsupported type "
                f"{type(value).__name__}; expected str, int, float, or bool."
            )
        cleaned[str(key)] = value
    return cleaned


def build_schema_documents(
    semantic_dir: Path | str = DEFAULT_SEMANTIC_DIR,
    graph_path: Path | str | None = DEFAULT_GRAPHML_PATH,
    require_graph: bool = True,
) -> list[SchemaDocument]:
    """Convert semantic YAML files (and optional Knowledge Graph) into embedding documents.

    Creates exactly one document per table description and one per column description,
    using stable IDs matching the NetworkX Knowledge Graph (`table:<name>`,
    `column:<table>.<col>`).
    """
    try:
        tables_data = load_semantic_yaml_files(semantic_dir)
    except GraphBuildError as exc:
        raise DocumentBuildError(str(exc)) from exc

    sem_path = Path(semantic_dir)
    graph: nx.MultiDiGraph | None = None
    if graph_path is not None:
        g_path = Path(graph_path)
        if g_path.exists():
            graph = load_graph_from_graphml(g_path)
        elif require_graph:
            raise FileNotFoundError(
                f"Knowledge Graph file not found at '{g_path}'. "
                "Run Phase 2 Part 4 ('python build_knowledge_graph.py') first."
            )

    documents: list[SchemaDocument] = []
    seen_ids: set[str] = set()

    for table_name, table_data in tables_data.items():
        table_desc = table_data.get("table_description", "")
        if not isinstance(table_desc, str) or not table_desc.strip():
            raise DocumentBuildError(f"Table '{table_name}' is missing a valid description.")

        t_id = table_node_id(table_name)
        if t_id in seen_ids:
            raise DocumentBuildError(f"Duplicate document ID detected: '{t_id}'.")
        seen_ids.add(t_id)

        try:
            source_file = str((sem_path / f"{table_name}.yaml").relative_to(PROJECT_ROOT)).replace("\\", "/")
        except ValueError:
            source_file = f"{table_name}.yaml"

        primary_keys = [str(pk) for pk in table_data.get("primary_keys", [])]
        fk_columns = {
            str(fk["column"])
            for fk in table_data.get("foreign_keys", [])
            if isinstance(fk, dict) and "column" in fk
        }

        if graph is not None:
            if t_id not in graph:
                raise DocumentBuildError(
                    f"Table node '{t_id}' missing from Knowledge Graph '{graph_path}'."
                )
            graph_pks = graph.nodes[t_id].get("primary_keys")
            if isinstance(graph_pks, str) and graph_pks:
                primary_keys_str = graph_pks
            else:
                primary_keys_str = ", ".join(primary_keys)
        else:
            primary_keys_str = ", ".join(primary_keys)

        table_meta = _validate_document_metadata(
            t_id,
            {
                "document_type": "table",
                "table_name": table_name,
                "description": table_desc.strip(),
                "source_file": source_file,
                "graph_node_id": t_id,
                "primary_keys": primary_keys_str,
                "column_count": len(table_data["columns"]),
            },
        )
        documents.append(
            SchemaDocument(
                doc_id=t_id,
                text=table_desc.strip(),
                metadata=table_meta,
            )
        )

        for col in table_data["columns"]:
            if not isinstance(col, dict):
                raise DocumentBuildError(
                    f"Malformed column entry in '{table_name}.yaml': expected mapping."
                )
            col_name = col.get("name")
            col_type = col.get("type")
            col_desc = col.get("description")
            if not isinstance(col_name, str) or not col_name.strip():
                raise DocumentBuildError(f"Column in '{table_name}.yaml' is missing 'name'.")
            if not isinstance(col_type, str) or not col_type.strip():
                raise DocumentBuildError(
                    f"Column '{table_name}.{col_name}' is missing 'type'."
                )
            if not isinstance(col_desc, str) or not col_desc.strip():
                raise DocumentBuildError(
                    f"Column '{table_name}.{col_name}' is missing 'description'."
                )

            col_name = col_name.strip()
            c_id = column_node_id(table_name, col_name)
            if c_id in seen_ids:
                raise DocumentBuildError(f"Duplicate document ID detected: '{c_id}'.")
            seen_ids.add(c_id)

            is_pk = bool(col.get("is_primary_key", col_name in primary_keys))
            is_fk = col_name in fk_columns

            if graph is not None:
                if c_id not in graph:
                    raise DocumentBuildError(
                        f"Column node '{c_id}' missing from Knowledge Graph '{graph_path}'."
                    )
                g_attrs = graph.nodes[c_id]
                is_pk = bool(g_attrs.get("is_primary_key", is_pk))
                is_fk = bool(g_attrs.get("is_foreign_key", is_fk))

            col_meta = _validate_document_metadata(
                c_id,
                {
                    "document_type": "column",
                    "table_name": table_name,
                    "column_name": col_name,
                    "data_type": col_type.strip(),
                    "is_primary_key": is_pk,
                    "is_foreign_key": is_fk,
                    "description": col_desc.strip(),
                    "source_file": source_file,
                    "graph_node_id": c_id,
                },
            )
            documents.append(
                SchemaDocument(
                    doc_id=c_id,
                    text=col_desc.strip(),
                    metadata=col_meta,
                )
            )

    return documents

