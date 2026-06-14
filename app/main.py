"""
RAG Technical Documentation Assistant - Enterprise Documentation Engine.

Endponts:
  POST /query       — Submit a question, get answer with citations
  POST /ingest      — Ingest files (upload) or URLs
  GET  /documents   — List indexed documents
  POST /feedback    — Submit thumbs up/down feedback
  GET  /health      — Health check
"""

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import List

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.models import (
    DocumentInfo,
    DocumentsResponse,
    FeedbackRequest,
    FeedbackResponse,
    IngestResponse,
    IngestURLRequest,
    QueryRequest,
    QueryResponse,
    GradingResult,
)
from app import ingest as ingest_module
from app import vectorstore as vs

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feedback store (in-memory + optional JSON file persistence)
# ---------------------------------------------------------------------------
FEEDBACK_FILE = Path("./feedback_log.json")
_feedback_store: list = []

if FEEDBACK_FILE.exists():
    try:
        _feedback_store = json.loads(FEEDBACK_FILE.read_text())
    except Exception:
        _feedback_store = []


def _save_feedback(entry: dict):
    _feedback_store.append(entry)
    try:
        FEEDBACK_FILE.write_text(json.dumps(_feedback_store, indent=2))
    except Exception as e:
        logger.warning(f"Could not persist feedback: {e}")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="RAG Technical Documentation Assistant",
    description=(
        "Enterprise-grade Retrieval-Augmented Generation engine powered by LangGraph.\n"
        "Delivers context-aware, verifiable answers from indexed knowledge bases."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Startup: ingest default docs if chroma is empty
# ---------------------------------------------------------------------------
@app.on_event("startup")
async def startup_event():
    count = vs.collection_count()
    logger.info(f"Vector store has {count} chunks on startup")
    if count == 0:
        default_docs = Path("./docs")
        if default_docs.exists():
            files = list(default_docs.glob("*.md")) + list(default_docs.glob("*.txt"))
            if files:
                logger.info(f"Auto-ingesting {len(files)} default docs")
                result = ingest_module.ingest_files([str(f) for f in files])
                logger.info(f"Auto-ingest result: {result}")


# ---------------------------------------------------------------------------
# POST /query
# ---------------------------------------------------------------------------
@app.post("/query", response_model=QueryResponse, summary="Ask a question")
async def query_endpoint(req: QueryRequest):
    """
    Submit a natural language question. Returns an answer grounded in indexed docs,
    with inline citations and source references.
    """
    if vs.collection_count() == 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No documents indexed. Use POST /ingest to add documents first.",
        )

    # Import here to avoid model loading at startup if not needed
    from app.graph import run_query

    chat_history = None
    if req.chat_history:
        chat_history = [{"question": m.question, "answer": m.answer} for m in req.chat_history]

    try:
        result = run_query(
            question=req.question,
            session_id=req.session_id,
            chat_history=chat_history,
        )
    except RuntimeError as e:
        # e.g. missing GROQ_API_KEY
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.exception("Error running RAG pipeline")
        raise HTTPException(status_code=500, detail=f"Pipeline error: {str(e)}")

    return QueryResponse(
        answer=result["answer"],
        query_type=result["query_type"],
        rewritten_query=result["rewritten_query"],
        sources=result["sources"],
        retries=result["retries"],
        grading_results=[GradingResult(**g) for g in result["grading_results"]],
    )


# ---------------------------------------------------------------------------
# POST /ingest  — file upload
# ---------------------------------------------------------------------------
@app.post("/ingest", response_model=IngestResponse, summary="Ingest documents")
async def ingest_endpoint(
    files: List[UploadFile] = File(default=[]),
    urls: str = Form(default=""),  # comma-separated URLs
):
    """
    Ingest documents into the vector store.
    - Upload files (Markdown, TXT, HTML) via multipart form
    - Pass comma-separated URLs in the `urls` form field
    """
    paths_to_ingest = []
    url_list = []
    temp_files = []

    # Save uploaded files to temp dir
    if files:
        tmp_dir = Path("/tmp/rag_uploads")
        tmp_dir.mkdir(exist_ok=True)
        for upload in files:
            if upload.filename:
                dest = tmp_dir / upload.filename
                dest.write_bytes(await upload.read())
                paths_to_ingest.append(str(dest))
                temp_files.append(dest)

    # Handle URL list
    if urls:
        url_list = [u.strip() for u in urls.split(",") if u.strip()]
        paths_to_ingest.extend(url_list)

    if not paths_to_ingest:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide at least one file or URL.",
        )

    result = ingest_module.ingest_files(paths_to_ingest)

    # Cleanup temp files
    for f in temp_files:
        try:
            f.unlink()
        except Exception:
            pass

    return IngestResponse(
        ingested=result["ingested"],
        chunks=result["chunks"],
        sources=result.get("sources", []),
        failed=result.get("failed", []),
    )


# ---------------------------------------------------------------------------
# POST /ingest/urls  — JSON body alternative
# ---------------------------------------------------------------------------
@app.post("/ingest/urls", response_model=IngestResponse, summary="Ingest URLs (JSON)")
async def ingest_urls_endpoint(req: IngestURLRequest):
    """Ingest documents from URLs provided as JSON."""
    result = ingest_module.ingest_files(req.urls)
    return IngestResponse(
        ingested=result["ingested"],
        chunks=result["chunks"],
        sources=result.get("sources", []),
        failed=result.get("failed", []),
    )


# ---------------------------------------------------------------------------
# GET /documents
# ---------------------------------------------------------------------------
@app.get("/documents", response_model=DocumentsResponse, summary="List indexed documents")
async def list_documents():
    """Returns all source documents currently indexed in the vector store."""
    docs = vs.list_documents()
    total_chunks = vs.collection_count()
    return DocumentsResponse(
        total_documents=len(docs),
        total_chunks=total_chunks,
        documents=[DocumentInfo(**d) for d in docs],
    )


# ---------------------------------------------------------------------------
# POST /feedback
# ---------------------------------------------------------------------------
@app.post("/feedback", response_model=FeedbackResponse, summary="Submit answer feedback")
async def feedback_endpoint(req: FeedbackRequest):
    """
    Submit thumbs up/down feedback for a generated answer.
    Feedback is persisted to feedback_log.json for later analysis.
    """
    entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "question": req.question,
        "answer": req.answer[:500],  # truncate for storage
        "rating": req.rating,
        "comment": req.comment,
        "session_id": req.session_id,
    }
    _save_feedback(entry)
    logger.info(f"Feedback received: {req.rating} for '{req.question[:60]}'")

    return FeedbackResponse(
        status="ok",
        message=f"Thank you for your feedback ({req.rating})!",
    )


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------
@app.get("/health", summary="Health check")
async def health():
    return {
        "status": "ok",
        "chunks_indexed": vs.collection_count(),
        "groq_key_set": bool(os.getenv("GROQ_API_KEY")),
    }
