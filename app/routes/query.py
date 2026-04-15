import logging
import time

from fastapi import APIRouter, Body, HTTPException, Request

from app.db.faiss_store import faiss_store
from app.models.schemas import QueryRequest, QueryResponse, TestRagResponse
from app.services.chunking import chunk_text
from app.services.embedding import embedding_service
from app.services.llm import generate_answer
from app.services.rate_limiter import limiter
from app.services.retrieval import retrieve_relevant_chunks

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Query"])


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Ask a question over uploaded documents",
    description=(
        "Retrieves the most relevant chunks from FAISS and sends them with your question "
        "to Ollama (`llama3`) to generate a grounded answer. "
        "Use `mode=fast` for lower latency. Rate limit: 5 requests/minute."
    ),
)
@limiter.limit("5/minute")
async def query_documents(request: Request, payload: QueryRequest = Body(...)) -> QueryResponse:
    if faiss_store.count() == 0:
        raise HTTPException(
            status_code=400,
            detail=(
                "No indexed document chunks found yet. Upload a file and wait a few seconds "
                "for background processing to finish."
            ),
        )

    start = time.perf_counter()
    try:
        retrieved_chunks = retrieve_relevant_chunks(payload.question, top_k=payload.top_k)
        if not retrieved_chunks:
            raise HTTPException(status_code=404, detail="No relevant chunks found for this query.")

        context = "\n\n".join(retrieved_chunks)
        # Context cap significantly improves local model latency on CPU.
        context = context[:1800] if payload.mode == "fast" else context[:3200]
        answer = generate_answer(
            context=context,
            question=payload.question,
            mode=payload.mode,
            model=payload.model,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        latency_ms = (time.perf_counter() - start) * 1000
        logger.info("Query latency=%.2f ms", latency_ms)

    return QueryResponse(answer=answer, retrieved_chunks=retrieved_chunks, latency_ms=round(latency_ms, 2))


@router.post(
    "/test-rag",
    response_model=TestRagResponse,
    summary="Run an end-to-end pipeline self-test",
    description=(
        "Inserts sample text, creates embeddings, indexes in FAISS, retrieves context, "
        "and generates an answer using Ollama."
    ),
)
async def test_rag_pipeline() -> TestRagResponse:
    sample_text = (
        "FastAPI is a modern web framework for building APIs with Python. "
        "RAG stands for Retrieval-Augmented Generation, where retrieved context "
        "is passed to a language model to improve answer quality. "
        "FAISS is commonly used to store vector embeddings for semantic search."
    )
    sample_question = "What does RAG mean?"

    chunks = chunk_text(sample_text, chunk_size=600, overlap=100)
    embeddings = embedding_service.encode_texts(chunks)
    faiss_store.add_embeddings(embeddings, chunks)

    retrieved_chunks = retrieve_relevant_chunks(sample_question, top_k=3)
    if not retrieved_chunks:
        raise HTTPException(status_code=500, detail="Test retrieval failed.")

    try:
        answer = generate_answer(context="\n\n".join(retrieved_chunks), question=sample_question)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return TestRagResponse(answer=answer, retrieved_chunks=retrieved_chunks)
