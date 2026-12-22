"""Validate generated semantic YAML files against data/extracted_schema.json."""

import json
from pathlib import Path
from typing import Any

import yaml

from db.connection import PROJECT_ROOT
from db.schema_extractor import DEFAULT_SCHEMA_JSON_PATH

DEFAULT_SEMANTIC_DIR = PROJECT_ROOT / "semantic"


def load_extracted_schema(schema_path: Path | str = DEFAULT_SCHEMA_JSON_PATH) -> dict[str, Any]:
    """Load the extracted database schema JSON produced in Phase 1, Part 2."""
    path = Path(schema_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Extracted schema JSON not found at {path}. Run 'python extract_schema.py' first."
        )
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def validate_table_yaml_file(
    yaml_file: Path,
    table_name: str,
    expected_table: dict[str, Any],
) -> dict[str, int]:
    """Parse and validate a single table YAML file against its extracted schema."""
    with yaml_file.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise AssertionError(f"{yaml_file.name}: YAML root must be a mapping.")

    required_keys = {
        "table_name",
        "table_description",
        "primary_keys",
        "columns",
        "foreign_keys",
        "relationships",
    }
    missing_keys = required_keys - set(data.keys())
    if missing_keys:
        raise AssertionError(f"{yaml_file.name}: Missing required keys {sorted(missing_keys)}.")

    if data["table_name"] != table_name:
        raise AssertionError(
            f"{yaml_file.name}: 'table_name' is '{data['table_name']}', expected '{table_name}'."
        )

    if not isinstance(data["table_description"], str) or not data["table_description"].strip():
        raise AssertionError(f"{yaml_file.name}: Empty or invalid 'table_description'.")

    if data["primary_keys"] != expected_table["primary_keys"]:
        raise AssertionError(
            f"{yaml_file.name}: 'primary_keys' {data['primary_keys']} != {expected_table['primary_keys']}."
        )

    # Validate all columns
    expected_cols = [col["name"] for col in expected_table["columns"]]
    yaml_cols = data["columns"]
    if not isinstance(yaml_cols, list):
        raise AssertionError(f"{yaml_file.name}: 'columns' must be a list.")

    found_cols = [col.get("name") for col in yaml_cols if isinstance(col, dict)]
    if found_cols != expected_cols:
        raise AssertionError(
            f"{yaml_file.name}: Columns mismatch. Found {found_cols}, expected {expected_cols}."
        )

    for col in yaml_cols:
        desc = col.get("description")
        if not isinstance(desc, str) or not desc.strip():
            raise AssertionError(
                f"{yaml_file.name}: Missing description for column '{col.get('name')}'."
            )

    # Validate all foreign keys and relationship descriptions
    expected_fks = [
        (fk["column"], fk["referenced_table"], fk["referenced_column"])
        for fk in expected_table["foreign_keys"]
    ]
    yaml_fks = data["foreign_keys"]
    yaml_rels = data["relationships"]

    if not isinstance(yaml_fks, list) or not isinstance(yaml_rels, list):
        raise AssertionError(f"{yaml_file.name}: 'foreign_keys' and 'relationships' must be lists.")

    found_fks = [
        (fk.get("column"), fk.get("referenced_table"), fk.get("referenced_column"))
        for fk in yaml_fks
        if isinstance(fk, dict)
    ]
    if sorted(found_fks) != sorted(expected_fks):
        raise AssertionError(
            f"{yaml_file.name}: Foreign keys mismatch. Found {found_fks}, expected {expected_fks}."
        )

    found_rels = [
        (
            rel.get("source_table"),
            rel.get("source_column"),
            rel.get("referenced_table"),
            rel.get("referenced_column"),
        )
        for rel in yaml_rels
        if isinstance(rel, dict)
    ]
    expected_rels = [(table_name, col, ref_t, ref_c) for col, ref_t, ref_c in expected_fks]
    if sorted(found_rels) != sorted(expected_rels):
        raise AssertionError(
            f"{yaml_file.name}: Relationships mismatch. Found {found_rels}, expected {expected_rels}."
        )

    for rel in yaml_rels:
        rel_desc = rel.get("description")
        if not isinstance(rel_desc, str) or not rel_desc.strip():
            raise AssertionError(
                f"{yaml_file.name}: Missing relationship description for {rel}."
            )
        for token in (
            rel["source_table"],
            rel["source_column"],
            rel["referenced_table"],
            rel["referenced_column"],
        ):
            if token not in rel_desc:
                raise AssertionError(
                    f"{yaml_file.name}: Relationship description must include '{token}'."
                )

    return {
        "columns": len(yaml_cols),
        "foreign_keys": len(yaml_fks),
        "relationships": len(yaml_rels),
    }


def is_valid_table_yaml(
    yaml_file: Path,
    table_name: str,
    expected_table: dict[str, Any],
) -> bool:
    """Return True if yaml_file exists and passes full schema/YAML validation."""
    if not yaml_file.exists():
        return False
    try:
        validate_table_yaml_file(yaml_file, table_name, expected_table)
        return True
    except (OSError, AssertionError, yaml.YAMLError):
        return False


def validate_semantic_directory(
    schema_path: Path | str = DEFAULT_SCHEMA_JSON_PATH,
    semantic_dir: Path | str = DEFAULT_SEMANTIC_DIR,
) -> dict[str, Any]:
    """Parse and validate all semantic YAML files against the extracted SQLite schema."""
    schema = load_extracted_schema(schema_path)
    expected_tables: dict[str, dict[str, Any]] = schema["tables"]

    sem_path = Path(semantic_dir)
    if not sem_path.exists():
        raise FileNotFoundError(
            f"Semantic directory not found at {sem_path}. "
            "Run 'python generate_semantic_yaml.py' first."
        )

    yaml_files = sorted(sem_path.glob("*.yaml"))
    expected_names = sorted(expected_tables.keys())
    found_names = sorted(file.stem for file in yaml_files)

    if len(yaml_files) != len(expected_names) or found_names != expected_names:
        missing = sorted(set(expected_names) - set(found_names))
        extra = sorted(set(found_names) - set(expected_names))
        raise AssertionError(
            f"YAML file mismatch in {sem_path}. Expected {len(expected_names)} files, "
            f"found {len(yaml_files)}. Missing: {missing}, Extra: {extra}"
        )

    total_columns = 0
    total_fks = 0
    total_relationships = 0

    for yaml_file in yaml_files:
        table_name = yaml_file.stem
        counts = validate_table_yaml_file(yaml_file, table_name, expected_tables[table_name])
        total_columns += counts["columns"]
        total_fks += counts["foreign_keys"]
        total_relationships += counts["relationships"]

    return {
        "semantic_dir": str(sem_path),
        "yaml_files_validated": len(yaml_files),
        "tables_validated": len(expected_names),
        "columns_validated": total_columns,
        "foreign_keys_validated": total_fks,
        "relationships_validated": total_relationships,
    }
