"""Standalone CLI script to validate generated semantic YAML files."""

import sys

from semantic_gen.validator import validate_semantic_directory


def main() -> int:
    """Run PyYAML parsing and schema completeness checks on semantic/*.yaml."""
    try:
        summary = validate_semantic_directory()
        print("SEMANTIC YAML VALIDATION PASSED:")
        print(f"  - Directory: {summary['semantic_dir']}")
        print(f"  - YAML files validated: {summary['yaml_files_validated']}")
        print(f"  - Tables validated: {summary['tables_validated']}")
        print(f"  - Columns validated: {summary['columns_validated']}")
        print(f"  - Foreign keys preserved: {summary['foreign_keys_validated']}")
        print(f"  - Relationship descriptions validated: {summary['relationships_validated']}")
        return 0
    except (FileNotFoundError, AssertionError, Exception) as exc:
        print(f"VALIDATION FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

