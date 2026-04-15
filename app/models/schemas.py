from __future__ import annotations

from typing import Literal
from typing import List

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        description="Natural language question that should be answered from uploaded documents.",
        examples=["What are the key benefits mentioned in the policy document?"],
    )
    top_k: int = Field(
        default=1,
        ge=1,
        le=3,
        description="How many top relevant chunks to retrieve from FAISS.",
        examples=[1],
    )
    mode: Literal["fast", "balanced"] = Field(
        default="fast",
        description="`fast` returns quicker shorter answers. `balanced` uses more tokens for richer answers.",
        examples=["fast"],
    )
    model: str = Field(
        default="phi3:mini",
        min_length=1,
        description="Ollama model name to use for generation.",
        examples=["phi3:mini"],
    )


class QueryResponse(BaseModel):
    answer: str = Field(description="Final generated answer from Ollama using retrieved context.")
    retrieved_chunks: List[str]
    latency_ms: float = Field(description="End-to-end request latency in milliseconds.")


class UploadResponse(BaseModel):
    message: str = Field(description="Upload and background processing status message.")
    filename: str = Field(description="Stored filename in local data directory.")


class HealthResponse(BaseModel):
    status: str = Field(description="Overall service health. 'ok' or 'degraded'.")
    components: dict = Field(description="Component-by-component health check statuses.")


class TestRagResponse(BaseModel):
    answer: str
    retrieved_chunks: List[str]
