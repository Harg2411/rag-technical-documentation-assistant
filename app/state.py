"""
State schema for the RAG LangGraph workflow.
Defines the data that flows between all nodes.
"""

from typing import TypedDict, List, Optional, Annotated
from langchain_core.documents import Document
import operator


class GraphState(TypedDict):
    """
    State object shared across all LangGraph nodes.

    Fields:
        question:        The original user question (never mutated)
        rewritten_query: Query after analysis/rewriting (starts as question)
        retrieved_docs:  Raw chunks from vector store
        relevant_docs:   Filtered chunks after grading
        answer:          Final generated answer with citations
        retries:         Number of query-rewrite retries (max 2)
        query_type:      Classified type: conceptual | how-to | troubleshooting | api-reference
        grading_results: Per-chunk grading decisions (for debugging)
        session_id:      Optional session ID for conversation memory
        chat_history:    List of prior (question, answer) tuples for multi-turn
    """
    question: str
    rewritten_query: str
    retrieved_docs: List[Document]
    relevant_docs: List[Document]
    answer: str
    retries: int
    query_type: str
    grading_results: List[dict]
    session_id: Optional[str]
    chat_history: List[dict]
