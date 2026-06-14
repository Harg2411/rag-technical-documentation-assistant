"""
Vector store module using ChromaDB.

Embedding strategy (priority order):
  1. sentence-transformers BAAI/bge-small-en-v1.5  (best quality, requires torch)
  2. ChromaDB default ONNX all-MiniLM-L6-v2        (no torch, requires internet)
  3. Built-in TF-IDF hash embedding                (always works, zero dependencies)

The code auto-detects which is available. In production, set EMBED_BACKEND=sentence_transformers
or EMBED_BACKEND=openai and provide the appropriate API key.
"""

import os
import logging
import hashlib
import numpy as np
from pathlib import Path
from typing import List

import chromadb
from chromadb import EmbeddingFunction, Embeddings
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION_NAME = "rag_docs"
EMBED_DIM = 384

_client = None
_collection = None


# ---------------------------------------------------------------------------
# Embedding functions
# ---------------------------------------------------------------------------

class TFIDFHashEmbedding(EmbeddingFunction):
    """
    Fallback embedding: character n-gram hashing (bag-of-words style).
    Works with zero dependencies. Suitable for demo/testing.
    For production: replace with sentence-transformers or OpenAI embeddings.
    """
    def __call__(self, input: List[str]) -> Embeddings:
        results = []
        for text in input:
            vec = np.zeros(EMBED_DIM, dtype=np.float32)
            tokens = text.lower().split()
            # Unigrams + bigrams
            ngrams = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
            for ng in ngrams:
                h = int(hashlib.sha256(ng.encode()).hexdigest(), 16)
                idx = h % EMBED_DIM
                vec[idx] += 1.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            results.append(vec.tolist())
        return results


def _make_embedding_function() -> EmbeddingFunction:
    """Pick the best available embedding backend."""
    backend = os.getenv("EMBED_BACKEND", "auto")
    
    if backend in ("sentence_transformers", "auto"):
        try:
            from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
            model = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
            ef = SentenceTransformerEmbeddingFunction(model_name=model)
            # Quick test
            ef(["test"])
            logger.info(f"✓ Using SentenceTransformer: {model}")
            return ef
        except Exception as e:
            logger.warning(f"SentenceTransformer unavailable: {e}")

    if backend in ("onnx", "auto"):
        try:
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
            ef = DefaultEmbeddingFunction()
            ef(["test"])
            logger.info("✓ Using ChromaDB default ONNX embedding")
            return ef
        except Exception as e:
            logger.warning(f"ONNX embedding unavailable: {e}")

    logger.warning("⚠ Using fallback TF-IDF hash embedding (demo quality). "
                   "Set EMBED_BACKEND=sentence_transformers for production.")
    return TFIDFHashEmbedding()


# ---------------------------------------------------------------------------
# Collection
# ---------------------------------------------------------------------------

def _get_collection():
    global _client, _collection
    if _collection is None:
        Path(CHROMA_PATH).mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=CHROMA_PATH)
        ef = _make_embedding_function()
        _collection = _client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"ChromaDB ready: {_collection.count()} chunks in '{COLLECTION_NAME}'")
    return _collection


def add_documents(docs: List[Document]) -> int:
    col = _get_collection()
    if not docs:
        return 0
    ids, texts, metas = [], [], []
    for doc in docs:
        doc_id = hashlib.md5(doc.page_content.encode()).hexdigest()[:16]
        ids.append(doc_id)
        texts.append(doc.page_content)
        metas.append({k: str(v) for k, v in doc.metadata.items()})
    col.upsert(ids=ids, documents=texts, metadatas=metas)
    logger.info(f"Upserted {len(ids)} chunks. Total: {col.count()}")
    return len(ids)


def similarity_search(query: str, k: int = 5) -> List[Document]:
    col = _get_collection()
    if col.count() == 0:
        return []
    results = col.query(
        query_texts=[query],
        n_results=min(k, col.count()),
        include=["documents", "metadatas", "distances"],
    )
    return [
        Document(page_content=text, metadata=meta)
        for text, meta in zip(results["documents"][0], results["metadatas"][0])
    ]


def list_documents() -> List[dict]:
    col = _get_collection()
    try:
        result = col.get(include=["metadatas"])
        seen = {}
        for meta in result["metadatas"]:
            src = meta.get("source", "unknown")
            if src not in seen:
                seen[src] = {"source": src, "title": meta.get("title", src.split("/")[-1]), "chunk_count": 0}
            seen[src]["chunk_count"] += 1
        return list(seen.values())
    except Exception as e:
        logger.error(f"Error listing documents: {e}")
        return []


def collection_count() -> int:
    return _get_collection().count()
