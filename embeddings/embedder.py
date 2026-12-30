"""Dual-provider embedding generator supporting PyTorch (local) and ONNX Runtime (production)."""

from __future__ import annotations

import json
import math
import os
import threading
from contextlib import nullcontext
from pathlib import Path
from typing import Any

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_PROVIDER = "torch"
SUPPORTED_EMBEDDING_PROVIDERS: tuple[str, ...] = ("torch", "onnx")

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_MODEL_CACHE_LOCK = threading.Lock()
_ENCODE_LOCK = threading.Lock()
_SHARED_MODELS: dict[str, Any] = {}


class EmbeddingModelError(RuntimeError):
    """Raised when loading or running the embedding model fails."""


class EmbeddingValidationError(ValueError):
    """Raised when generated embeddings fail dimensionality or numerical checks."""


def _load_optional_dotenv() -> None:
    """Load root .env without overriding shell environment variables."""
    dotenv_path = _PROJECT_ROOT / ".env"
    if not dotenv_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path, override=False)
    except ImportError:
        pass


def get_embedding_provider(provider: str | None = None) -> str:
    """Resolve and validate the active embedding provider ('torch' or 'onnx')."""
    if provider is None:
        if "EMBEDDING_PROVIDER" not in os.environ:
            _load_optional_dotenv()
        raw = os.environ.get("EMBEDDING_PROVIDER", DEFAULT_EMBEDDING_PROVIDER)
    else:
        raw = provider

    normalized = str(raw).strip().lower() or DEFAULT_EMBEDDING_PROVIDER
    if normalized not in SUPPORTED_EMBEDDING_PROVIDERS:
        raise EmbeddingModelError(
            f"Unsupported EMBEDDING_PROVIDER '{raw}'. "
            f"Supported providers: {', '.join(SUPPORTED_EMBEDDING_PROVIDERS)}."
        )
    return normalized


def _configure_cpu_env_threads() -> None:
    """Limit OpenMP/tokenizer thread arenas to avoid multi-hundred-MB thread pool bloat."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")


def _configure_lean_cpu_runtime() -> Any | None:
    """Configure single-threaded CPU execution for PyTorch when torch provider is active."""
    _configure_cpu_env_threads()
    try:
        import torch

        torch.set_num_threads(1)
        return torch
    except Exception:
        return None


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


def _download_hf_file(
    hf_hub_download_fn: Any,
    repo_id: str,
    filename: str,
    *,
    required: bool = True,
) -> str | None:
    """Fetch a HuggingFace Hub file using local cache first, falling back to network download."""
    try:
        return hf_hub_download_fn(repo_id=repo_id, filename=filename, local_files_only=True)
    except Exception:
        try:
            return hf_hub_download_fn(repo_id=repo_id, filename=filename)
        except Exception as exc:
            if required:
                raise EmbeddingModelError(
                    f"Failed to resolve '{filename}' for model '{repo_id}': {exc}"
                ) from exc
            return None


class _OnnxSentenceEmbedder:
    """ONNX Runtime CPU embedder matching SentenceTransformers tokenization, pooling, and normalization."""

    def __init__(self, model_name: str) -> None:
        _configure_cpu_env_threads()
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        try:
            import numpy as np
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise EmbeddingModelError(
                "ONNX embedding provider requires 'onnxruntime', 'tokenizers', "
                f"'huggingface-hub', and 'numpy': {exc}"
            ) from exc

        self._np = np
        self.model_name = model_name

        tokenizer_path = _download_hf_file(hf_hub_download, model_name, "tokenizer.json", required=True)
        model_path = _download_hf_file(hf_hub_download, model_name, "onnx/model.onnx", required=True)
        sbert_cfg_path = _download_hf_file(
            hf_hub_download, model_name, "sentence_bert_config.json", required=False
        )
        pooling_cfg_path = _download_hf_file(
            hf_hub_download, model_name, "1_Pooling/config.json", required=False
        )

        max_seq_length = 256
        if sbert_cfg_path:
            try:
                sbert_cfg = json.loads(Path(sbert_cfg_path).read_text(encoding="utf-8"))
                if isinstance(sbert_cfg.get("max_seq_length"), int) and sbert_cfg["max_seq_length"] > 0:
                    max_seq_length = int(sbert_cfg["max_seq_length"])
            except Exception:
                pass

        self._embedding_dim = 384
        self._pooling_mode = "mean"
        if pooling_cfg_path:
            try:
                pooling_cfg = json.loads(Path(pooling_cfg_path).read_text(encoding="utf-8"))
                if isinstance(pooling_cfg.get("word_embedding_dimension"), int):
                    self._embedding_dim = int(pooling_cfg["word_embedding_dimension"])
                if pooling_cfg.get("pooling_mode_cls_token") and not pooling_cfg.get(
                    "pooling_mode_mean_tokens", True
                ):
                    self._pooling_mode = "cls"
            except Exception:
                pass

        try:
            tokenizer = Tokenizer.from_file(str(tokenizer_path))
            tokenizer.enable_truncation(max_length=max_seq_length)
            pad_id = tokenizer.token_to_id("[PAD]")
            tokenizer.enable_padding(pad_id=pad_id if pad_id is not None else 0, pad_token="[PAD]")
            self._tokenizer = tokenizer

            sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = 1
            sess_options.inter_op_num_threads = 1
            sess_options.enable_mem_pattern = True
            # Disable persistent CPU memory arena by default to avoid retaining peak activation buffers on low-RAM hosts.
            arena_raw = (os.environ.get("ONNX_ENABLE_CPU_MEM_ARENA") or "false").strip().lower()
            sess_options.enable_cpu_mem_arena = arena_raw in ("1", "true", "yes", "on")
            self._session = ort.InferenceSession(
                str(model_path),
                sess_options=sess_options,
                providers=["CPUExecutionProvider"],
            )
            self._input_names = {inp.name for inp in self._session.get_inputs()}
            outputs = self._session.get_outputs()
            if outputs and len(outputs[0].shape) >= 3 and isinstance(outputs[0].shape[-1], int):
                self._embedding_dim = int(outputs[0].shape[-1])
        except Exception as exc:
            raise EmbeddingModelError(
                f"Failed to initialize ONNX Runtime session for '{model_name}': {exc}"
            ) from exc

    def get_sentence_embedding_dimension(self) -> int:
        return self._embedding_dim

    def encode(
        self,
        texts: list[str],
        *,
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
        batch_size: int | None = None,
    ) -> Any:
        del convert_to_numpy, show_progress_bar
        np = self._np
        if not texts:
            return np.empty((0, self._embedding_dim), dtype=np.float32)

        eff_batch = (
            max(1, int(batch_size))
            if batch_size is not None
            else max(1, int(os.environ.get("ONNX_EMBED_BATCH_SIZE", "8")))
        )
        pooled_batches: list[Any] = []
        for start in range(0, len(texts), eff_batch):
            batch_texts = texts[start : start + eff_batch]
            encodings = self._tokenizer.encode_batch(batch_texts)
            input_ids = np.array([enc.ids for enc in encodings], dtype=np.int64)
            attention_mask = np.array([enc.attention_mask for enc in encodings], dtype=np.int64)
            feed: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in self._input_names:
                feed["token_type_ids"] = np.array([enc.type_ids for enc in encodings], dtype=np.int64)

            token_embeddings = self._session.run(None, feed)[0]
            if self._pooling_mode == "cls":
                pooled = token_embeddings[:, 0].copy()
            else:
                mask_expanded = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
                summed = np.sum(token_embeddings * mask_expanded, axis=1)
                counts = np.clip(mask_expanded.sum(axis=1), a_min=1e-9, a_max=None)
                pooled = summed / counts

            if normalize_embeddings:
                norms = np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), a_min=1e-12, a_max=None)
                pooled = pooled / norms

            pooled_batches.append(pooled)
            del encodings, input_ids, attention_mask, feed, token_embeddings

        return pooled_batches[0] if len(pooled_batches) == 1 else np.vstack(pooled_batches)


class SchemaEmbedder:
    """Loads an embedding model (cached once per provider+model) and produces validated vectors."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        model_instance: Any | None = None,
        normalize_embeddings: bool = True,
        provider: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.normalize_embeddings = normalize_embeddings
        self._owns_custom_instance = model_instance is not None
        if model_instance is not None:
            self.provider = get_embedding_provider(provider) if provider is not None else "custom"
            self._model = model_instance
        else:
            self.provider = get_embedding_provider(provider)
            self._model = self._get_or_load_shared_model(model_name, provider=self.provider)

        dim = None
        get_dim = getattr(self._model, "get_embedding_dimension", None) or getattr(
            self._model, "get_sentence_embedding_dimension", None
        )
        if callable(get_dim):
            dim = get_dim()
        self.embedding_dimension: int | None = int(dim) if dim is not None else None

    @staticmethod
    def _cache_key(model_name: str, provider: str) -> str:
        # Preserve plain model_name key for torch to remain compatible with existing tests/callers.
        return model_name if provider == "torch" else f"{provider}::{model_name}"

    @classmethod
    def _get_or_load_shared_model(
        cls,
        model_name: str,
        provider: str = DEFAULT_EMBEDDING_PROVIDER,
    ) -> Any:
        """Share one model instance process-wide so concurrent services never duplicate weights."""
        resolved_provider = get_embedding_provider(provider)
        key = cls._cache_key(model_name, resolved_provider)
        with _MODEL_CACHE_LOCK:
            cached = _SHARED_MODELS.get(key)
            if cached is not None:
                return cached
            if resolved_provider == "onnx":
                loaded = cls._load_onnx_backend(model_name)
            else:
                loaded = cls._load_sentence_transformer(model_name)
            _SHARED_MODELS[key] = loaded
            return loaded

    @staticmethod
    def _load_onnx_backend(model_name: str) -> Any:
        """Load ONNX Runtime embedder on CPU without importing PyTorch or SentenceTransformers."""
        return _OnnxSentenceEmbedder(model_name)

    @staticmethod
    def _load_sentence_transformer(model_name: str) -> Any:
        """Import and load SentenceTransformer on CPU with local-cache fast path."""
        _configure_lean_cpu_runtime()
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingModelError(
                "The 'sentence-transformers' package is not installed. "
                "Install it with: pip install sentence-transformers"
            ) from exc

        try:
            # Try cached local files first to avoid HuggingFace Hub metadata network overhead when cached.
            try:
                model = SentenceTransformer(model_name, device="cpu", local_files_only=True)
            except Exception:
                model = SentenceTransformer(model_name, device="cpu")
            if hasattr(model, "eval"):
                model.eval()
            return model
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

        if not self._owns_custom_instance and self.provider == "torch":
            torch_mod = _configure_lean_cpu_runtime()
            ctx = torch_mod.inference_mode() if torch_mod is not None else nullcontext()
        else:
            _configure_cpu_env_threads()
            ctx = nullcontext()

        try:
            with _ENCODE_LOCK, ctx:
                raw_vectors = self._model.encode(
                    texts,
                    convert_to_numpy=True,
                    normalize_embeddings=self.normalize_embeddings,
                    show_progress_bar=False,
                )
        except TypeError:
            with _ENCODE_LOCK, ctx:
                raw_vectors = self._model.encode(texts)
        except Exception as exc:
            raise EmbeddingModelError(
                f"Embedding generation failed using '{self.model_name}' ({self.provider}): {exc}"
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
