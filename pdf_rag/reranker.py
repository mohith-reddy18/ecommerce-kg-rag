"""Lazy singleton Cross-Encoder reranker reused from Intelligent-RAG with graceful fallback."""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

from pdf_rag.config import DEFAULT_RERANKER_MODEL

logger = logging.getLogger(__name__)

_RERANKER_LOCK = threading.Lock()
_SHARED_RERANKERS: dict[str, Any] = {}


class PDFReranker:
    """Optional Stage-2 Cross-Encoder reranker loaded lazily on first PDF retrieval."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        model_name: str = DEFAULT_RERANKER_MODEL,
        model_instance: Any | None = None,
    ) -> None:
        self.enabled = enabled
        self.model_name = model_name
        self._model = model_instance
        self._load_failed = False

    def _get_model(self) -> Any | None:
        if not self.enabled or self._load_failed:
            return None
        if self._model is not None:
            return self._model
        with _RERANKER_LOCK:
            if self.model_name in _SHARED_RERANKERS:
                self._model = _SHARED_RERANKERS[self.model_name]
                return self._model
            try:
                os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
                os.environ.setdefault("OMP_NUM_THREADS", "1")
                from sentence_transformers import CrossEncoder

                try:
                    model = CrossEncoder(self.model_name, local_files_only=True)
                except Exception:
                    model = CrossEncoder(self.model_name)
                _SHARED_RERANKERS[self.model_name] = model
                self._model = model
                return model
            except Exception as exc:
                self._load_failed = True
                logger.warning(
                    "Cross-encoder reranker '%s' unavailable (%s); falling back to hybrid scores.",
                    self.model_name,
                    type(exc).__name__,
                )
                return None

    def rerank(self, query: str, texts: list[str]) -> list[float] | None:
        """Return cross-encoder relevance scores, or None when disabled/unavailable."""
        if not texts:
            return []
        model = self._get_model()
        if model is None:
            return None
        try:
            pairs = [(query, t) for t in texts]
            scores = model.predict(pairs)
            return [float(s) for s in scores]
        except Exception as exc:
            logger.warning("Reranker prediction failed (%s); keeping hybrid order.", type(exc).__name__)
            return None

