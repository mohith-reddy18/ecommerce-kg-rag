"""Build a directed NetworkX MultiDiGraph Knowledge Graph from semantic YAML files."""

from pathlib import Path
from typing import Any

import networkx as nx
import yaml

from db.connection import PROJECT_ROOT

DEFAULT_SEMANTIC_DIR = PROJECT_ROOT / "semantic"


class GraphBuildError(ValueError):
    """Raised when semantic YAML files are missing, malformed, or inconsistent."""


def table_node_id(table_name: str) -> str:
    """Return the stable node ID for a database table."""
    return f"table:{table_name}"


def column_node_id(table_name: str, column_name: str) -> str:
    """Return the stable node ID for a database column."""
    return f"column:{table_name}.{column_name}"


def load_semantic_yaml_files(
    semantic_dir: Path | str = DEFAULT_SEMANTIC_DIR,
) -> dict[str, dict[str, Any]]:
    """Dynamically load and validate the structure of all *.yaml files in semantic/."""
    sem_path = Path(semantic_dir)
    if not sem_path.exists():
        raise FileNotFoundError(
            f"Semantic YAML directory not found at '{sem_path}'. "
            "Run Phase 1 Part 3 ('python generate_semantic_yaml.py') first."
        )

    yaml_files = sorted(sem_path.glob("*.yaml"))
    if not yaml_files:
        raise GraphBuildError(
            f"No semantic YAML files (*.yaml) found in '{sem_path}'."
        )

    loaded_tables: dict[str, dict[str, Any]] = {}
    for yaml_file in yaml_files:
        try:
            with yaml_file.open("r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle)
        except yaml.YAMLError as exc:
            raise GraphBuildError(
                f"Malformed YAML syntax in '{yaml_file.name}': {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise GraphBuildError(
                f"Malformed semantic file '{yaml_file.name}': root must be a YAML mapping."
            )

        required_keys = {"table_name", "table_description", "columns", "foreign_keys"}
        missing_keys = sorted(required_keys - set(data.keys()))
        if missing_keys:
            raise GraphBuildError(
                f"Malformed semantic file '{yaml_file.name}': missing keys {missing_keys}."
            )

        table_name = data["table_name"]
        if not isinstance(table_name, str) or not table_name.strip():
            raise GraphBuildError(
                f"Invalid 'table_name' in '{yaml_file.name}'."
            )

        if table_name != yaml_file.stem:
            raise GraphBuildError(
                f"Table name mismatch in '{yaml_file.name}': expected '{yaml_file.stem}', "
                f"got '{table_name}'."
            )

        if table_name in loaded_tables:
            raise GraphBuildError(f"Duplicate table definition for '{table_name}'.")

        if not isinstance(data["table_description"], str) or not data["table_description"].strip():
            raise GraphBuildError(
                f"Missing or empty 'table_description' in '{yaml_file.name}'."
            )

        if not isinstance(data["columns"], list) or not data["columns"]:
            raise GraphBuildError(
                f"Missing or invalid 'columns' list in '{yaml_file.name}'."
            )

        if not isinstance(data["foreign_keys"], list):
            raise GraphBuildError(
                f"Invalid 'foreign_keys' list in '{yaml_file.name}'."
            )

        loaded_tables[table_name] = data

    return loaded_tables


def build_knowledge_graph(
    semantic_dir: Path | str = DEFAULT_SEMANTIC_DIR,
) -> nx.MultiDiGraph:
    """Build a directed MultiDiGraph with table nodes, column nodes, HAS_COLUMN, and REFERENCES edges."""
    tables_data = load_semantic_yaml_files(semantic_dir)
    graph = nx.MultiDiGraph()

    # Pass 1: Add all table nodes, column nodes, and HAS_COLUMN edges.
    for table_name, table_data in tables_data.items():
        t_node = table_node_id(table_name)
        primary_keys = [str(pk) for pk in table_data.get("primary_keys", [])]
        fk_columns = {
            str(fk["column"])
            for fk in table_data.get("foreign_keys", [])
            if isinstance(fk, dict) and "column" in fk
        }

        graph.add_node(
            t_node,
            node_type="table",
            table_name=table_name,
            description=table_data["table_description"].strip(),
            primary_keys=", ".join(primary_keys),
        )

        seen_columns: set[str] = set()
        for col in table_data["columns"]:
            if not isinstance(col, dict):
                raise GraphBuildError(
                    f"Malformed column entry in '{table_name}.yaml': expected mapping."
                )
            for required_col_key in ("name", "type", "description"):
                value = col.get(required_col_key)
                if not isinstance(value, str) or not value.strip():
                    raise GraphBuildError(
                        f"Missing or empty '{required_col_key}' for column in '{table_name}.yaml'."
                    )

            col_name = col["name"].strip()
            if col_name in seen_columns:
                raise GraphBuildError(
                    f"Duplicate column '{col_name}' in '{table_name}.yaml'."
                )
            seen_columns.add(col_name)

            c_node = column_node_id(table_name, col_name)
            default_val = col.get("default_value")
            graph.add_node(
                c_node,
                node_type="column",
                column_name=col_name,
                parent_table=table_name,
                data_type=col["type"].strip(),
                description=col["description"].strip(),
                is_primary_key=bool(col.get("is_primary_key", col_name in primary_keys)),
                is_foreign_key=col_name in fk_columns,
                not_null=bool(col.get("not_null", False)),
                default_value="" if default_val is None else str(default_val),
            )

            graph.add_edge(
                t_node,
                c_node,
                key="HAS_COLUMN",
                edge_type="HAS_COLUMN",
                table_name=table_name,
                column_name=col_name,
            )

    # Pass 2: Add all REFERENCES edges between column nodes using actual FK metadata.
    for table_name, table_data in tables_data.items():
        rel_descriptions: dict[tuple[str, str, str], str] = {}
        for rel in table_data.get("relationships", []) or []:
            if not isinstance(rel, dict):
                continue
            key = (
                str(rel.get("source_column", "")),
                str(rel.get("referenced_table", "")),
                str(rel.get("referenced_column", "")),
            )
            desc = rel.get("description")
            if isinstance(desc, str) and desc.strip():
                rel_descriptions[key] = desc.strip()

        for fk_index, fk in enumerate(table_data["foreign_keys"]):
            if not isinstance(fk, dict):
                raise GraphBuildError(
                    f"Malformed foreign key entry in '{table_name}.yaml': expected mapping."
                )
            for req_fk_key in ("column", "referenced_table", "referenced_column"):
                val = fk.get(req_fk_key)
                if not isinstance(val, str) or not val.strip():
                    raise GraphBuildError(
                        f"Missing '{req_fk_key}' in foreign key of '{table_name}.yaml'."
                    )

            src_col = fk["column"].strip()
            ref_table = fk["referenced_table"].strip()
            ref_col = fk["referenced_column"].strip()

            src_node = column_node_id(table_name, src_col)
            target_node = column_node_id(ref_table, ref_col)

            if src_node not in graph:
                raise GraphBuildError(
                    f"Foreign key source column node '{src_node}' does not exist in graph."
                )
            if target_node not in graph:
                raise GraphBuildError(
                    f"Foreign key target column node '{target_node}' (referenced by '{src_node}') "
                    "does not exist in graph."
                )

            on_update = str(fk.get("on_update", "NO ACTION"))
            on_delete = str(fk.get("on_delete", "NO ACTION"))
            rel_desc = rel_descriptions.get(
                (src_col, ref_table, ref_col),
                f"{table_name}.{src_col} references {ref_table}.{ref_col}.",
            )

            graph.add_edge(
                src_node,
                target_node,
                key=f"REFERENCES:{table_name}.{src_col}->{ref_table}.{ref_col}:{fk_index}",
                edge_type="REFERENCES",
                source_table=table_name,
                source_column=src_col,
                referenced_table=ref_table,
                referenced_column=ref_col,
                on_update=on_update,
                on_delete=on_delete,
                description=rel_desc,
            )

    return graph

