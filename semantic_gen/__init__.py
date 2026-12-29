"""Semantic YAML generation and validation package for Phase 1, Part 3."""

from __future__ import annotations

from typing import Any

__all__ = [
    "DEFAULT_GROQ_MODEL",
    "DEFAULT_SEMANTIC_DIR",
    "GroqConfigError",
    "GroqGenerationError",
    "GroqRateLimitError",
    "GroqSemanticClient",
    "SemanticGenerationRunError",
    "get_groq_model",
    "generate_all_semantic_yaml",
    "generate_semantic_yaml_with_report",
    "is_valid_table_yaml",
    "validate_table_yaml_file",
    "validate_semantic_directory",
]


def __getattr__(name: str) -> Any:
    """Lazy re-exports so lightweight services (e.g., pg_mcp_server) avoid importing groq."""
    if name in {
        "DEFAULT_GROQ_MODEL",
        "GroqConfigError",
        "GroqGenerationError",
        "GroqRateLimitError",
        "GroqSemanticClient",
        "get_groq_model",
    }:
        from semantic_gen import groq_client

        return getattr(groq_client, name)
    if name in {
        "DEFAULT_SEMANTIC_DIR",
        "is_valid_table_yaml",
        "validate_semantic_directory",
        "validate_table_yaml_file",
    }:
        from semantic_gen import validator

        return getattr(validator, name)
    if name in {
        "SemanticGenerationRunError",
        "generate_all_semantic_yaml",
        "generate_semantic_yaml_with_report",
    }:
        from semantic_gen import yaml_generator

        return getattr(yaml_generator, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

