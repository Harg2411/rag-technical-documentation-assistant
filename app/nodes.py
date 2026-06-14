"""
LangGraph nodes for the self-corrective RAG workflow.

Node order:
  query_analysis → retrieve → grade_documents
      ↓ (relevant)                ↓ (none relevant, retry < 2)
  generate ← hallucination_check  rewrite_and_retrieve
      ↓ (pass)
   [END]
"""

import os
import json
import logging
from typing import Literal

from langchain_core.documents import Document
from langchain_groq import ChatGroq

from app.state import GraphState
from app import vectorstore as vs

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# LLM setup — Groq Llama 3.3 70B (generous free tier, very fast)
# ---------------------------------------------------------------------------
def _get_llm(temperature: float = 0.0) -> ChatGroq:
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY environment variable is not set.")
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=temperature,
        groq_api_key=api_key,
    )


# ---------------------------------------------------------------------------
# Node 1: Query Analysis
# ---------------------------------------------------------------------------
def query_analysis(state: GraphState) -> GraphState:
    """
    Rewrites the user query to improve retrieval quality and
    classifies the query type (conceptual | how-to | troubleshooting | api-reference).
    """
    llm = _get_llm()
    question = state["question"]
    history_ctx = ""
    if state.get("chat_history"):
        last = state["chat_history"][-1]
        history_ctx = f"\nPrevious Q: {last['question']}\nPrevious A summary: {last['answer'][:200]}"

    prompt = f"""You are a query optimizer for a technical documentation search system.

Given the user's question{history_ctx}, do TWO things:
1. Rewrite the query to be more specific and retrieval-friendly. 
   - Add relevant technical synonyms if helpful
   - Expand abbreviations
   - Resolve pronouns using prior context if provided
2. Classify the query as ONE of: conceptual | how-to | troubleshooting | api-reference

Return ONLY valid JSON with keys "rewritten_query" and "query_type". No explanation.

User question: {question}"""

    try:
        response = llm.invoke(prompt)
        raw = response.content.strip()
        # Strip markdown fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        parsed = json.loads(raw)
        rewritten = parsed.get("rewritten_query", question)
        query_type = parsed.get("query_type", "conceptual")
    except Exception as e:
        logger.warning(f"Query analysis fallback: {e}")
        rewritten = question
        query_type = "conceptual"

    logger.info(f"Query type: {query_type} | Rewritten: {rewritten}")
    return {**state, "rewritten_query": rewritten, "query_type": query_type}


# ---------------------------------------------------------------------------
# Node 2: Retrieve
# ---------------------------------------------------------------------------
def retrieve(state: GraphState) -> GraphState:
    """
    Performs vector similarity search using the rewritten query.
    Returns top-5 chunks with source metadata.
    """
    query = state.get("rewritten_query") or state["question"]
    k = 5
    docs = vs.similarity_search(query, k=k)
    logger.info(f"Retrieved {len(docs)} chunks for: {query}")
    return {**state, "retrieved_docs": docs}


# ---------------------------------------------------------------------------
# Node 3: Document Grading
# ---------------------------------------------------------------------------
def grade_documents(state: GraphState) -> GraphState:
    """
    Uses an LLM to grade each retrieved chunk as relevant/irrelevant.
    Filters the list to keep only relevant chunks.
    """
    llm = _get_llm()
    question = state["question"]
    docs = state["retrieved_docs"]
    relevant = []
    grading_results = []

    for doc in docs:
        prompt = f"""You are a relevance grader for a RAG system. 
        
Assess if the document chunk is relevant to answering the user's question.
Respond ONLY with JSON: {{"score": "yes"}} or {{"score": "no"}}

Question: {question}
Document chunk:
\"\"\"{doc.page_content[:600]}\"\"\"
"""
        try:
            resp = llm.invoke(prompt)
            raw = resp.content.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            grade = json.loads(raw).get("score", "no").lower()
        except Exception as e:
            logger.warning(f"Grading error: {e}")
            grade = "yes"  # fail open

        grading_results.append({
            "source": doc.metadata.get("source", "unknown"),
            "grade": grade,
            "snippet": doc.page_content[:100],
        })
        if grade == "yes":
            relevant.append(doc)

    logger.info(f"Grading: {len(relevant)}/{len(docs)} chunks relevant")
    return {**state, "relevant_docs": relevant, "grading_results": grading_results}


# ---------------------------------------------------------------------------
# Node 4: Generation
# ---------------------------------------------------------------------------
def generate(state: GraphState) -> GraphState:
    """
    Generates a grounded answer from relevant docs.
    Includes inline citations referencing source documents.
    """
    llm = _get_llm(temperature=0.2)
    question = state["question"]
    docs = state["relevant_docs"]

    # Build numbered context with source labels
    context_parts = []
    for i, doc in enumerate(docs, 1):
        src = doc.metadata.get("source", "unknown")
        title = doc.metadata.get("title", src.split("/")[-1])
        context_parts.append(f"[{i}] Source: {title}\n{doc.page_content}")
    context = "\n\n---\n\n".join(context_parts)

    # Include chat history if available
    history_ctx = ""
    if state.get("chat_history"):
        history_lines = []
        for h in state["chat_history"][-3:]:  # last 3 turns
            history_lines.append(f"Q: {h['question']}\nA: {h['answer']}")
        history_ctx = "\n\nConversation history:\n" + "\n\n".join(history_lines)

    prompt = f"""You are a technical documentation assistant. Answer the question using ONLY the provided context.
- Be accurate and concise
- Cite sources inline as [1], [2], etc.
- If the context is insufficient, say "The provided documents don't contain enough information to fully answer this question." then give what you can
- Do NOT make up information{history_ctx}

Context:
{context}

Question: {question}

Answer:"""

    resp = llm.invoke(prompt)
    answer = resp.content.strip()

    # Append source bibliography
    sources_used = list({doc.metadata.get("source", "unknown") for doc in docs})
    bib = "\n\n**Sources:**\n" + "\n".join(
        f"[{i+1}] {src}" for i, src in enumerate(sources_used)
    )
    answer += bib

    logger.info(f"Generated answer ({len(answer)} chars)")
    return {**state, "answer": answer}


# ---------------------------------------------------------------------------
# Node 5: Hallucination Check
# ---------------------------------------------------------------------------
def hallucination_check(state: GraphState) -> GraphState:
    """
    Self-RAG style: verifies the generated answer is grounded in the context.
    If hallucination detected, appends a warning to the answer.
    """
    llm = _get_llm()
    docs = state["relevant_docs"]
    answer = state["answer"]

    context = "\n\n".join(d.page_content for d in docs[:3])

    prompt = f"""You are a hallucination detector. 
    
Check if the answer contains claims NOT supported by the context.
Return ONLY JSON: {{"hallucination": "yes"}} or {{"hallucination": "no"}}

Context:
\"\"\"{context[:1500]}\"\"\"

Answer: {answer[:800]}"""

    try:
        resp = llm.invoke(prompt)
        raw = resp.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1].lstrip("json")
        result = json.loads(raw).get("hallucination", "no").lower()
    except Exception as e:
        logger.warning(f"Hallucination check error: {e}")
        result = "no"

    if result == "yes":
        warning = (
            "\n\n⚠️ **Note:** The answer may contain information not fully supported "
            "by the retrieved documents. Please verify against official sources."
        )
        answer = answer + warning
        logger.warning("Hallucination detected — warning appended")

    return {**state, "answer": answer}


# ---------------------------------------------------------------------------
# Node 6: Fallback (no relevant docs, retry limit hit)
# ---------------------------------------------------------------------------
def fallback_response(state: GraphState) -> GraphState:
    """Returns a graceful 'I don't know' when retries are exhausted."""
    answer = (
        "I couldn't find relevant information in the indexed documentation to answer "
        f"your question: **{state['question']}**\n\n"
        "Suggestions:\n"
        "- Try rephrasing your question\n"
        "- Ensure the relevant documentation has been ingested via POST /ingest\n"
        "- Check GET /documents to see what's indexed"
    )
    return {**state, "answer": answer}


# ---------------------------------------------------------------------------
# Conditional routing functions
# ---------------------------------------------------------------------------
def route_after_grading(state: GraphState) -> Literal["generate", "rewrite_query", "fallback"]:
    """Route based on whether relevant documents were found."""
    has_relevant = len(state.get("relevant_docs", [])) > 0
    retries = state.get("retries", 0)

    if has_relevant:
        return "generate"
    elif retries < 2:
        return "rewrite_query"
    else:
        return "fallback"


def rewrite_query(state: GraphState) -> GraphState:
    """
    Re-rewrites the query with a different angle and increments retry counter.
    Called when document grading finds no relevant chunks.
    """
    llm = _get_llm()
    original = state["question"]
    current = state.get("rewritten_query", original)
    retries = state.get("retries", 0)

    prompt = f"""The previous query failed to retrieve relevant documentation.

Original question: {original}
Previous query attempt: {current}
Attempt number: {retries + 1}

Rewrite the query differently — try alternative terminology, more general phrasing, 
or focus on a different aspect of the question.
Return ONLY the rewritten query string, nothing else."""

    try:
        resp = llm.invoke(prompt)
        new_query = resp.content.strip().strip('"').strip("'")
    except Exception as e:
        logger.warning(f"Rewrite error: {e}")
        new_query = original

    logger.info(f"Rewritten query (attempt {retries + 1}): {new_query}")
    return {**state, "rewritten_query": new_query, "retries": retries + 1}
