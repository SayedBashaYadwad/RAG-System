from __future__ import annotations

import logging
from threading import Lock
from typing import Iterable

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class EmbeddingService:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model: SentenceTransformer | None = None
        self._lock = Lock()

    def _load_model(self) -> SentenceTransformer:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    logger.info("Loading embedding model: %s", self.model_name)
                    self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode_texts(self, texts: Iterable[str]) -> np.ndarray:
        model = self._load_model()
        vectors = model.encode(list(texts), convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        model = self._load_model()
        vector = model.encode([query], convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vector, dtype=np.float32)

    def health_check(self) -> bool:
        try:
            self._load_model()
            return True
        except Exception:
            logger.exception("Embedding model health check failed")
            return False


embedding_service = EmbeddingService()
