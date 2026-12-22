"""Diagnose accessible Groq models and test JSON-mode chat completion."""

import sys

from db.schema_extractor import DEFAULT_SCHEMA_JSON_PATH
from semantic_gen.groq_client import (
    DEFAULT_GROQ_MODEL,
    GroqConfigError,
    GroqGenerationError,
    GroqSemanticClient,
)
from semantic_gen.yaml_generator import load_extracted_schema

# Non-chat / audio / moderation models to skip when ranking JSON-mode candidates.
NON_CHAT_KEYWORDS = ("whisper", "tts", "playai", "guard", "safeguard", "prompt-guard")

# Preferred production chat models in priority order (only selected if present in models.list()).
PREFERRED_MODELS = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "qwen/qwen3-32b",
    "meta-llama/llama-4-scout-17b-16e-instruct",
]


def _is_chat_candidate(model_id: str) -> bool:
    lowered = model_id.lower()
    return not any(keyword in lowered for keyword in NON_CHAT_KEYWORDS)


def _rank_candidates(available_models: list[str]) -> list[str]:
    chat_models = [m for m in available_models if _is_chat_candidate(m)]
    preferred = [m for m in PREFERRED_MODELS if m in chat_models]
    remaining = [m for m in chat_models if m not in preferred]
    return preferred + remaining


def main() -> int:
    """List accessible Groq models, test JSON mode, and run a 1-table semantic check."""
    try:
        client = GroqSemanticClient()
        print(f"Configured model: {client.model} (default: {DEFAULT_GROQ_MODEL})")
        print("Querying Groq API client.models.list()...")

        available = client.list_available_models()
        print(f"\nAccessible model IDs ({len(available)}):")
        if not available:
            print("  (none returned — check your Groq project Model Permissions / API key restrictions)")
            return 1

        for model_id in available:
            print(f"  - {model_id}")

        print(
            f"\nIs '{DEFAULT_GROQ_MODEL}' in returned list? "
            f"{'YES' if DEFAULT_GROQ_MODEL in available else 'NO'}"
        )

        candidates = _rank_candidates(available)
        if not candidates:
            print("\nNo chat-capable models found in the accessible model list.")
            return 1

        selected_model: str | None = None
        for candidate in candidates:
            print(f"\nTesting JSON mode with '{candidate}'...")
            try:
                result = client.test_json_mode(candidate)
                print(f"  JSON mode OK: {result}")
                selected_model = candidate
                break
            except (GroqConfigError, GroqGenerationError) as exc:
                print(f"  Skipped '{candidate}': {exc}")

        if not selected_model:
            print("\nNo accessible model passed JSON-mode verification.")
            return 1

        # Test a small real semantic-description call on one table ('customers').
        print(f"\nRunning 1-table semantic description test ('customers') with '{selected_model}'...")
        test_client = GroqSemanticClient(model=selected_model)
        schema = load_extracted_schema(DEFAULT_SCHEMA_JSON_PATH)
        sample = test_client.generate_table_semantics("customers", schema["tables"]["customers"])
        print("  1-table semantic generation OK:")
        print(f"  table_description: {sample['table_description']}")
        print(f"  columns described: {len(sample['column_descriptions'])}")

        print("\nRECOMMENDED NEXT COMMAND:")
        if selected_model != client.model:
            print(f'  $env:GROQ_MODEL = "{selected_model}"')
        print("  python generate_semantic_yaml.py")
        return 0
    except (GroqConfigError, GroqGenerationError, FileNotFoundError) as exc:
        print(f"\nDIAGNOSTIC ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

