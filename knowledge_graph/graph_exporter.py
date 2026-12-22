"""Export and reload the NetworkX Knowledge Graph in GraphML and JSON formats."""

import json
from pathlib import Path
from typing import Any

import networkx as nx

from db.connection import PROJECT_ROOT

DEFAULT_GRAPH_DIR = PROJECT_ROOT / "data" / "knowledge_graph"
DEFAULT_GRAPHML_PATH = DEFAULT_GRAPH_DIR / "ecommerce_kg.graphml"
DEFAULT_JSON_PATH = DEFAULT_GRAPH_DIR / "ecommerce_kg.json"


def export_graph_to_graphml(
    graph: nx.MultiDiGraph,
    output_path: Path | str = DEFAULT_GRAPHML_PATH,
) -> Path:
    """Save the Knowledge Graph in GraphML format."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(graph, path)
    return path


def load_graph_from_graphml(input_path: Path | str = DEFAULT_GRAPHML_PATH) -> nx.MultiDiGraph:
    """Load a GraphML file back into a NetworkX MultiDiGraph."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"GraphML file not found at '{path}'.")
    loaded = nx.read_graphml(path)
    if isinstance(loaded, nx.MultiDiGraph):
        return loaded
    return nx.MultiDiGraph(loaded)


def export_graph_to_json(
    graph: nx.MultiDiGraph,
    output_path: Path | str = DEFAULT_JSON_PATH,
) -> Path:
    """Save the Knowledge Graph in NetworkX node-link JSON format."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = nx.node_link_data(graph)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
    return path


def load_graph_from_json(input_path: Path | str = DEFAULT_JSON_PATH) -> nx.MultiDiGraph:
    """Load a node-link JSON file back into a NetworkX MultiDiGraph."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Graph JSON file not found at '{path}'.")
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    loaded = nx.node_link_graph(data, directed=True, multigraph=True)
    if isinstance(loaded, nx.MultiDiGraph):
        return loaded
    return nx.MultiDiGraph(loaded)


def export_knowledge_graph(
    graph: nx.MultiDiGraph,
    output_dir: Path | str = DEFAULT_GRAPH_DIR,
) -> dict[str, Path]:
    """Export the Knowledge Graph to both GraphML and JSON inside output_dir."""
    target_dir = Path(output_dir)
    graphml_path = export_graph_to_graphml(graph, target_dir / DEFAULT_GRAPHML_PATH.name)
    json_path = export_graph_to_json(graph, target_dir / DEFAULT_JSON_PATH.name)
    return {
        "graphml": graphml_path,
        "json": json_path,
    }

