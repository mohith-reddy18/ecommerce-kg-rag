"""Generate one semantic YAML documentation file per database table with safe resume."""

import os
import tempfile
from pathlib import Path
from typing import Any

import yaml

from db.connection import PROJECT_ROOT
from db.schema_extractor import DEFAULT_SCHEMA_JSON_PATH
from semantic_gen.groq_client import GroqSemanticClient
from semantic_gen.validator import is_valid_table_yaml, load_extracted_schema

DEFAULT_SEMANTIC_DIR = PROJECT_ROOT / "semantic"


class SemanticGenerationRunError(RuntimeError):
    """Raised when generation stops on a table, preserving run progress counts."""

    def __init__(self, message: str, report: dict[str, Any]) -> None:
        super().__init__(message)
        self.report = report


def build_table_yaml_document(
    table_name: str,
    table_schema: dict[str, Any],
    semantics: dict[str, Any],
) -> dict[str, Any]:
    """Combine exact extracted schema metadata with Groq-generated descriptions."""
    col_descriptions = semantics["column_descriptions"]

    columns_section: list[dict[str, Any]] = []
    for col in table_schema.get("columns", []):
        columns_section.append(
            {
                "name": col["name"],
                "type": col["type"],
                "not_null": col["not_null"],
                "default_value": col["default_value"],
                "is_primary_key": col["is_primary_key"],
                "description": col_descriptions[col["name"]],
            }
        )

    foreign_keys_section: list[dict[str, Any]] = [
        {
            "column": fk["column"],
            "referenced_table": fk["referenced_table"],
            "referenced_column": fk["referenced_column"],
            "on_update": fk.get("on_update", "NO ACTION"),
            "on_delete": fk.get("on_delete", "NO ACTION"),
        }
        for fk in table_schema.get("foreign_keys", [])
    ]

    return {
        "table_name": table_name,
        "table_description": semantics["table_description"],
        "primary_keys": list(table_schema.get("primary_keys", [])),
        "columns": columns_section,
        "foreign_keys": foreign_keys_section,
        "relationships": list(semantics["relationships"]),
    }


def write_yaml_atomically(target_file: Path, yaml_doc: dict[str, Any]) -> None:
    """Write YAML to a temporary file in the target folder, then atomically replace."""
    target_file.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_file.stem}.",
        suffix=".yaml.tmp",
        dir=target_file.parent,
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as yaml_file:
            yaml.safe_dump(
                yaml_doc,
                yaml_file,
                sort_keys=False,
                allow_unicode=True,
                default_flow_style=False,
                width=100,
            )
            yaml_file.flush()
            os.fsync(yaml_file.fileno())
        os.replace(tmp_path, target_file)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def generate_semantic_yaml_with_report(
    schema_path: Path | str = DEFAULT_SCHEMA_JSON_PATH,
    output_dir: Path | str = DEFAULT_SEMANTIC_DIR,
    groq_client: GroqSemanticClient | None = None,
) -> dict[str, Any]:
    """Sequentially generate missing or invalid semantic YAML files and return a summary."""
    schema = load_extracted_schema(schema_path)
    tables = schema.get("tables", {})
    if not tables:
        raise ValueError(f"No tables found in {schema_path}.")

    client = groq_client or GroqSemanticClient()
    semantic_dir = Path(output_dir)
    semantic_dir.mkdir(parents=True, exist_ok=True)

    skipped_files: list[Path] = []
    generated_files: list[Path] = []
    all_files: list[Path] = []
    total = len(tables)

    for index, (table_name, table_schema) in enumerate(tables.items(), start=1):
        target_file = semantic_dir / f"{table_name}.yaml"

        if is_valid_table_yaml(target_file, table_name, table_schema):
            print(f"[{index}/{total}] Skipping '{table_name}' (valid YAML already exists).")
            skipped_files.append(target_file)
            all_files.append(target_file)
            continue

        action_label = "Regenerating" if target_file.exists() else "Generating"
        reason = " (existing YAML is invalid/incomplete)" if target_file.exists() else ""
        print(f"[{index}/{total}] {action_label} semantic YAML for '{table_name}'{reason} via Groq ({client.model})...")

        try:
            semantics = client.generate_table_semantics(table_name, table_schema)
            yaml_doc = build_table_yaml_document(table_name, table_schema, semantics)
            write_yaml_atomically(target_file, yaml_doc)
            generated_files.append(target_file)
            all_files.append(target_file)
        except Exception as exc:
            report = {
                "semantic_dir": str(semantic_dir),
                "total_tables": total,
                "skipped_count": len(skipped_files),
                "generated_count": len(generated_files),
                "failed_count": 1,
                "failed_table": table_name,
                "skipped_files": skipped_files,
                "generated_files": generated_files,
                "all_files": all_files,
            }
            raise SemanticGenerationRunError(
                f"Failed while generating semantic YAML for table '{table_name}': {exc}",
                report=report,
            ) from exc

    return {
        "semantic_dir": str(semantic_dir),
        "total_tables": total,
        "skipped_count": len(skipped_files),
        "generated_count": len(generated_files),
        "failed_count": 0,
        "failed_table": None,
        "skipped_files": skipped_files,
        "generated_files": generated_files,
        "all_files": all_files,
    }


def generate_all_semantic_yaml(
    schema_path: Path | str = DEFAULT_SCHEMA_JSON_PATH,
    output_dir: Path | str = DEFAULT_SEMANTIC_DIR,
    groq_client: GroqSemanticClient | None = None,
) -> list[Path]:
    """Generate one semantic YAML file for every missing/invalid table in extracted_schema.json."""
    report = generate_semantic_yaml_with_report(
        schema_path=schema_path,
        output_dir=output_dir,
        groq_client=groq_client,
    )
    return report["all_files"]
