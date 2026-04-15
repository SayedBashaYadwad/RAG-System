from __future__ import annotations

from fastapi import APIRouter

from app.db.faiss_store import faiss_store
from app.models.schemas import HealthResponse
from app.services.embedding import embedding_service
from app.services.llm import ollama_health_check

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Check service health",
    description="Verifies API runtime, FAISS state, embedding model loading, and Ollama reachability.",
)
async def health_check() -> HealthResponse:
    components = {
        "fastapi": True,
        "faiss_initialized": faiss_store.is_initialized(),
        "embedding_model_loaded": embedding_service.health_check(),
        "ollama_reachable": ollama_health_check(),
    }
    overall = "ok" if all(components.values()) else "degraded"
    return HealthResponse(status=overall, components=components)
