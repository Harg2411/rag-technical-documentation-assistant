"""
LangGraph StateGraph workflow assembly.

Graph topology:
    START
      │
      ▼
  query_analysis
      │
      ▼
    retrieve
      │
      ▼
  grade_documents ──── route_after_grading ───┐
      │                                       │
   "generate"                          "rewrite_query"
      │                                       │
      ▼                                       ▼
  hallucination_check               rewrite_query_node
      │                                       │
      ▼                                       └──► retrieve (loop back)
    END
                             "fallback" ──► fallback_response ──► END
"""

import logging
from langgraph.graph import StateGraph, END, START

from app.state import GraphState
from app.nodes import (
    query_analysis,
    retrieve,
    grade_documents,
    generate,
    hallucination_check,
    fallback_response,
    rewrite_query,
    route_after_grading,
)

logger = logging.getLogger(__name__)


def build_graph() -> StateGraph:
    """Build and compile the LangGraph workflow."""
    workflow = StateGraph(GraphState)

    # ── Add nodes ──────────────────────────────────────────────────────────
    workflow.add_node("query_analysis", query_analysis)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate", generate)
    workflow.add_node("hallucination_check", hallucination_check)
    workflow.add_node("fallback_response", fallback_response)
    workflow.add_node("rewrite_query_node", rewrite_query)

    # ── Add edges ──────────────────────────────────────────────────────────
    workflow.add_edge(START, "query_analysis")
    workflow.add_edge("query_analysis", "retrieve")
    workflow.add_edge("retrieve", "grade_documents")

    # Conditional routing after grading
    workflow.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query_node",
            "fallback": "fallback_response",
        },
    )

    # After rewriting, go back to retrieval (creates the self-corrective loop)
    workflow.add_edge("rewrite_query_node", "retrieve")

    # Generation → hallucination check → END
    workflow.add_edge("generate", "hallucination_check")
    workflow.add_edge("hallucination_check", END)

    # Fallback → END
    workflow.add_edge("fallback_response", END)

    return workflow.compile()


# Compile once at import time
rag_graph = build_graph()


def run_query(
    question: str,
    session_id: str | None = None,
    chat_history: list | None = None,
) -> dict:
    """
    Execute the full RAG workflow for a user question.

    Returns:
        dict with keys: answer, query_type, grading_results, retries, sources
    """
    initial_state: GraphState = {
        "question": question,
        "rewritten_query": question,
        "retrieved_docs": [],
        "relevant_docs": [],
        "answer": "",
        "retries": 0,
        "query_type": "conceptual",
        "grading_results": [],
        "session_id": session_id,
        "chat_history": chat_history or [],
    }

    logger.info(f"Running RAG pipeline for: {question[:80]}")
    final_state = rag_graph.invoke(initial_state)

    sources = list({
        doc.metadata.get("source", "unknown")
        for doc in final_state.get("relevant_docs", [])
    })

    return {
        "answer": final_state["answer"],
        "query_type": final_state["query_type"],
        "rewritten_query": final_state["rewritten_query"],
        "grading_results": final_state["grading_results"],
        "retries": final_state["retries"],
        "sources": sources,
    }
