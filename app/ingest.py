"""
Document Ingestion Pipeline.

Supports:
  - Local files: .md, .txt, .html
  - Remote URLs (fetched and parsed)

Chunking strategy:
  - RecursiveCharacterTextSplitter-equivalent using langchain_core
  - chunk_size=800, overlap=100
  - Rationale: technical docs have dense info; smaller chunks = more precise retrieval.
    Overlap preserves context across chunk boundaries (e.g., a code example split mid-block).
"""

import logging
import re
from pathlib import Path
from typing import List, Optional
from urllib.parse import urlparse

import requests
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pure-Python recursive splitter (avoids langchain_text_splitters torch dep)
# ---------------------------------------------------------------------------
class _RecursiveSplitter:
    """Minimal recursive character text splitter."""
    def __init__(self, chunk_size=800, chunk_overlap=100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = ["\n## ", "\n### ", "\n#### ", "\n\n", "\n", ". ", " ", ""]

    def _split(self, text: str, separators: list) -> list[str]:
        if not separators:
            return [text[i:i+self.chunk_size] for i in range(0, len(text), self.chunk_size - self.chunk_overlap)]
        sep = separators[0]
        rest = separators[1:]
        if sep and sep in text:
            parts = text.split(sep)
            chunks = []
            current = ""
            for part in parts:
                candidate = current + (sep if current else "") + part
                if len(candidate) <= self.chunk_size:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)
                    if len(part) > self.chunk_size:
                        chunks.extend(self._split(part, rest))
                        current = ""
                    else:
                        current = part
            if current:
                chunks.append(current)
            return chunks
        return self._split(text, rest)

    def split_documents(self, docs: List[Document]) -> List[Document]:
        result = []
        for doc in docs:
            raw_chunks = self._split(doc.page_content, self.separators)
            # Apply overlap between consecutive chunks
            overlapped = []
            for i, chunk in enumerate(raw_chunks):
                if i > 0 and len(overlapped) > 0:
                    prev = overlapped[-1].page_content
                    tail = prev[-self.chunk_overlap:] if len(prev) > self.chunk_overlap else prev
                    chunk = tail + chunk
                overlapped.append(Document(page_content=chunk.strip(), metadata=doc.metadata.copy()))
            result.extend(overlapped)
        return result


SPLITTER = _RecursiveSplitter(chunk_size=800, chunk_overlap=100)


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _load_file(path: Path) -> Optional[Document]:
    suffix = path.suffix.lower()
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        if suffix == ".html":
            text = re.sub(r"<[^>]+>", " ", text)
            text = re.sub(r"\s+", " ", text).strip()
        return Document(
            page_content=text,
            metadata={"source": str(path), "title": path.stem, "type": "file"},
        )
    except Exception as e:
        logger.error(f"Failed to load {path}: {e}")
        return None


def _load_url(url: str) -> Optional[Document]:
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "")
        text = resp.text
        if "html" in content_type:
            text = re.sub(r"<[^>]+>", " ", text)
            text = re.sub(r"\s+", " ", text).strip()
        title = urlparse(url).path.split("/")[-1] or urlparse(url).netloc
        return Document(
            page_content=text,
            metadata={"source": url, "title": title, "type": "url"},
        )
    except Exception as e:
        logger.error(f"Failed to fetch {url}: {e}")
        return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def ingest_files(paths: List[str]) -> dict:
    """Load and index a list of file paths or URLs."""
    from app.vectorstore import add_documents

    docs_raw = []
    failed = []

    for p in paths:
        if p.startswith("http://") or p.startswith("https://"):
            doc = _load_url(p)
        else:
            path = Path(p)
            if not path.exists():
                logger.warning(f"File not found: {p}")
                failed.append(p)
                continue
            doc = _load_file(path)

        if doc:
            docs_raw.append(doc)
        else:
            failed.append(p)

    if not docs_raw:
        return {"ingested": 0, "chunks": 0, "failed": failed}

    chunks = SPLITTER.split_documents(docs_raw)
    count = add_documents(chunks)

    return {
        "ingested": len(docs_raw),
        "chunks": count,
        "failed": failed,
        "sources": [d.metadata["source"] for d in docs_raw],
    }


def ingest_text(text: str, source_name: str = "uploaded_text") -> dict:
    from app.vectorstore import add_documents
    doc = Document(
        page_content=text,
        metadata={"source": source_name, "title": source_name, "type": "upload"},
    )
    chunks = SPLITTER.split_documents([doc])
    count = add_documents(chunks)
    return {"ingested": 1, "chunks": count, "sources": [source_name]}
