"""CLI script to generate semantic YAML files for all 15 tables using Groq."""

import sys

from semantic_gen.groq_client import GroqConfigError, GroqGenerationError, GroqSemanticClient
from semantic_gen.validator import validate_semantic_directory
from semantic_gen.yaml_generator import (
    SemanticGenerationRunError,
    generate_semantic_yaml_with_report,
)


def _print_generation_summary(report: dict) -> None:
    """Print clear counts of skipped, generated, and failed tables."""
    print("\nGENERATION SUMMARY:")
    print(f"  - Directory: {report['semantic_dir']}")
    print(f"  - Skipped (already valid): {report['skipped_count']}")
    print(f"  - Generated/Updated: {report['generated_count']}")
    print(f"  - Failed: {report['failed_count']}")
    if report.get("failed_table"):
        print(f"  - Failed table: {report['failed_table']}")


def main() -> int:
    """Verify Groq model access, resume/generate semantic YAML files, and validate them."""
    try:
        client = GroqSemanticClient()
        print(f"Verifying Groq model '{client.model}'...")
        client.verify_model()
        print(f"Model '{client.model}' verified.\n")

        report = generate_semantic_yaml_with_report(groq_client=client)
        _print_generation_summary(report)

        summary = validate_semantic_directory()
        print("\nVALIDATION PASSED:")
        print(f"  - YAML files validated: {summary['yaml_files_validated']}")
        print(f"  - Tables validated: {summary['tables_validated']}")
        print(f"  - Columns validated: {summary['columns_validated']}")
        print(f"  - Foreign keys preserved: {summary['foreign_keys_validated']}")
        print(f"  - Relationship descriptions validated: {summary['relationships_validated']}")
        return 0
    except SemanticGenerationRunError as exc:
        _print_generation_summary(exc.report)
        print(f"\nERROR: {exc}", file=sys.stderr)
        print(
            "All previously generated valid YAML files were preserved. "
            "Rerun 'python generate_semantic_yaml.py' to safely resume.",
            file=sys.stderr,
        )
        return 1
    except (GroqConfigError, GroqGenerationError, FileNotFoundError, AssertionError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
