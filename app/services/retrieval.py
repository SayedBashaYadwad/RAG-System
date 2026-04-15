from __future__ import annotations

import logging
from typing import List

from app.db.faiss_store import faiss_store
from app.services.embedding import embedding_service

logger = logging.getLogger(__name__)


def retrieve_relevant_chunks(question: str, top_k: int = 3) -> List[str]:
    query_embedding = embedding_service.encode_query(question)
    results = faiss_store.search(query_embedding, top_k=top_k)
    chunks = [item["chunk"] for item in results]
    logger.info("Retrieval results count=%s for query=%s", len(chunks), question[:100])
    return chunks
