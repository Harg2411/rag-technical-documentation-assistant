"""
Pydantic models for FastAPI request/response validation.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


# ── Query endpoint ──────────────────────────────────────────────────────────

class ChatMessage(BaseModel):
    question: str
    answer: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000,
                          description="The user's natural language question")
    session_id: Optional[str] = Field(None, description="Session ID for conversation memory")
    chat_history: Optional[List[ChatMessage]] = Field(
        default=None, description="Prior conversation turns for follow-up questions"
    )


class GradingResult(BaseModel):
    source: str
    grade: str
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    query_type: str
    rewritten_query: str
    sources: List[str]
    retries: int
    grading_results: List[GradingResult]


# ── Ingest endpoint ─────────────────────────────────────────────────────────

class IngestURLRequest(BaseModel):
    urls: List[str] = Field(..., min_length=1,
                             description="List of URLs to fetch and index")


class IngestResponse(BaseModel):
    ingested: int
    chunks: int
    sources: List[str]
    failed: List[str] = []


# ── Documents endpoint ──────────────────────────────────────────────────────

class DocumentInfo(BaseModel):
    source: str
    title: str
    chunk_count: int


class DocumentsResponse(BaseModel):
    total_documents: int
    total_chunks: int
    documents: List[DocumentInfo]


# ── Feedback endpoint ───────────────────────────────────────────────────────

class FeedbackRequest(BaseModel):
    question: str = Field(..., description="The question that was answered")
    answer: str = Field(..., description="The answer that was given")
    rating: str = Field(..., pattern="^(thumbs_up|thumbs_down)$",
                        description="thumbs_up or thumbs_down")
    comment: Optional[str] = Field(None, max_length=1000,
                                   description="Optional text comment")
    session_id: Optional[str] = None


class FeedbackResponse(BaseModel):
    status: str
    message: str
