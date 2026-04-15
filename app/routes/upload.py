from __future__ import annotations

import logging
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile, status

from app.db.faiss_store import faiss_store
from app.models.schemas import UploadResponse
from app.services.chunking import chunk_text
from app.services.embedding import embedding_service
from app.utils.parser import extract_text

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Upload"])

DATA_DIR = Path("data")
ALLOWED_EXTENSIONS = {".pdf", ".txt"}


def process_uploaded_file(file_path: str) -> None:
    try:
        text = extract_text(file_path)
        if not text:
            logger.warning("Uploaded file has no readable text: %s", file_path)
            return

        chunks = chunk_text(text=text, chunk_size=600, overlap=100)
        logger.info("Number of chunks created=%s file=%s", len(chunks), file_path)

        if not chunks:
            logger.warning("No chunks were created for file: %s", file_path)
            return

        embeddings = embedding_service.encode_texts(chunks)
        logger.info("Embedding shape=%s file=%s", tuple(embeddings.shape), file_path)
        faiss_store.add_embeddings(embeddings, chunks)
        logger.info("File indexed successfully: %s", file_path)
    except Exception:
        logger.exception("Failed to process uploaded file: %s", file_path)


@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload PDF/TXT document",
    description=(
        "Uploads a PDF or TXT file, stores it in the local `data/` directory, and starts "
        "background processing (text extraction, chunking, embedding, FAISS indexing)."
    ),
)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
) -> UploadResponse:
    extension = Path(file.filename or "").suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported file type. Please upload PDF or TXT.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = f"{uuid4()}_{Path(file.filename or 'file').name}"
    save_path = DATA_DIR / safe_name

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    save_path.write_bytes(content)
    logger.info("File uploaded: %s", str(save_path))
    background_tasks.add_task(process_uploaded_file, str(save_path))

    return UploadResponse(
        message="File uploaded successfully. Processing in background.",
        filename=safe_name,
    )
