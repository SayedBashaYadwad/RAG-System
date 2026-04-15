from __future__ import annotations

import logging
from threading import RLock
from typing import Dict, List

import faiss
import numpy as np

logger = logging.getLogger(__name__)


class FaissStore:
    def __init__(self) -> None:
        self.index: faiss.IndexFlatL2 | None = None
        self.chunks: List[str] = []
        self.metadata: List[Dict[str, str]] = []
        self.embedding_dim: int | None = None
        self._lock = RLock()

    def initialize(self, embedding_dim: int) -> None:
        with self._lock:
            if self.index is None:
                self.embedding_dim = embedding_dim
                self.index = faiss.IndexFlatL2(embedding_dim)
                logger.info("Initialized FAISS index with dim=%s", embedding_dim)

    def add_embeddings(self, embeddings: np.ndarray, chunks: List[str]) -> None:
        if embeddings.size == 0 or not chunks:
            return

        if embeddings.ndim != 2:
            raise ValueError("embeddings must be a 2D numpy array")

        if len(chunks) != embeddings.shape[0]:
            raise ValueError("chunks count must match number of embeddings")

        with self._lock:
            if self.index is None:
                self.initialize(embeddings.shape[1])

            assert self.embedding_dim is not None
            if embeddings.shape[1] != self.embedding_dim:
                raise ValueError("embedding dimension mismatch")

            self.index.add(embeddings)
            self.chunks.extend(chunks)
            self.metadata.extend([{"source": "uploaded_document"} for _ in chunks])
            logger.info("FAISS total vectors=%s", self.index.ntotal)

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> List[Dict[str, float | str]]:
        if self.index is None or self.index.ntotal == 0:
            return []

        distances, indices = self.index.search(query_embedding, top_k)
        results: List[Dict[str, float | str]] = []

        for idx, distance in zip(indices[0], distances[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            results.append(
                {
                    "chunk": self.chunks[idx],
                    "distance": float(distance),
                }
            )
        return results

    def count(self) -> int:
        if self.index is None:
            return 0
        return int(self.index.ntotal)

    def is_initialized(self) -> bool:
        return self.index is not None


faiss_store = FaissStore()
