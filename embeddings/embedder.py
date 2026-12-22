"""Sentence Transformers embedding generator for database schema descriptions."""

import math
from typing import Any

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingModelError(RuntimeError):
    """Raised when loading or running the Sentence Transformer embedding model fails."""


class EmbeddingValidationError(ValueError):
    """Raised when generated embeddings fail dimensionality or numerical checks."""


def validate_embeddings(
    embeddings: list[list[float]],
    expected_count: int,
    expected_dimension: int | None = None,
) -> int:
    """Verify embedding count, uniform dimensionality, and finite float values (no NaN/Inf)."""
    if len(embeddings) != expected_count:
        raise EmbeddingValidationError(
            f"Expected {expected_count} embeddings, got {len(embeddings)}."
        )
    if not embeddings:
        raise EmbeddingValidationError("Embeddings list cannot be empty.")

    dimension = expected_dimension if expected_dimension is not None else len(embeddings[0])
    if dimension <= 0:
        raise EmbeddingValidationError(f"Invalid embedding dimension: {dimension}.")

    for idx, vec in enumerate(embeddings):
        if len(vec) != dimension:
            raise EmbeddingValidationError(
                f"Embedding at index {idx} has dimension {len(vec)}, expected {dimension}."
            )
        for val in vec:
            if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise EmbeddingValidationError(
                    f"Embedding at index {idx} contains non-finite value: {val!r}."
                )

    return dimension


class SchemaEmbedder:
    """Loads a Sentence Transformer model and produces validated vector embeddings."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        model_instance: Any | None = None,
        normalize_embeddings: bool = True,
    ) -> None:
        self.model_name = model_name
        self.normalize_embeddings = normalize_embeddings
        if model_instance is not None:
            self._model = model_instance
        else:
            self._model = self._load_sentence_transformer(model_name)

        dim = None
        get_dim = getattr(self._model, "get_embedding_dimension", None) or getattr(
            self._model, "get_sentence_embedding_dimension", None
        )
        if callable(get_dim):
            dim = get_dim()
        self.embedding_dimension: int | None = int(dim) if dim is not None else None

    @staticmethod
    def _load_sentence_transformer(model_name: str) -> Any:
        """Import and load SentenceTransformer with a clear error on download/load failures."""
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingModelError(
                "The 'sentence-transformers' package is not installed. "
                "Install it with: pip install sentence-transformers"
            ) from exc

        try:
            return SentenceTransformer(model_name)
        except Exception as exc:
            raise EmbeddingModelError(
                f"Failed to load Sentence Transformer model '{model_name}': {exc}. "
                "Check internet access for first-time download or verify the model name/cache."
            ) from exc

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate and validate numerical embeddings for a list of schema descriptions."""
        if not texts:
            raise EmbeddingValidationError("Cannot embed an empty list of texts.")

        for idx, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise EmbeddingValidationError(
                    f"Document text at index {idx} is empty or not a string."
                )

        try:
            raw_vectors = self._model.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=self.normalize_embeddings,
                show_progress_bar=False,
            )
        except TypeError:
            # Support minimal custom/mock encoders that only implement encode(texts).
            raw_vectors = self._model.encode(texts)
        except Exception as exc:
            raise EmbeddingModelError(
                f"Embedding generation failed using '{self.model_name}': {exc}"
            ) from exc

        vectors: list[list[float]] = [
            [float(value) for value in row] for row in raw_vectors
        ]
        detected_dim = validate_embeddings(
            vectors,
            expected_count=len(texts),
            expected_dimension=self.embedding_dimension,
        )
        if self.embedding_dimension is None:
            self.embedding_dimension = detected_dim
        return vectors

