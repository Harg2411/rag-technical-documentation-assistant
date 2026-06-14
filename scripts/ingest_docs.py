#!/usr/bin/env python3
"""
Standalone document ingestion script.
Run this before starting the API server to pre-index the corpus.

Usage:
    python scripts/ingest_docs.py                          # ingest ./docs/*.md
    python scripts/ingest_docs.py --dir ./my_docs         # custom directory
    python scripts/ingest_docs.py --urls https://... ...  # ingest from URLs
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.ingest import ingest_files
from app.vectorstore import collection_count


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into ChromaDB")
    parser.add_argument("--dir", default="./docs", help="Directory with .md/.txt/.html files")
    parser.add_argument("--urls", nargs="*", help="URLs to fetch and index")
    parser.add_argument("--clear", action="store_true", help="Clear existing index first")
    args = parser.parse_args()

    if args.clear:
        import chromadb
        import os
        chroma_path = os.getenv("CHROMA_PATH", "./chroma_db")
        client = chromadb.PersistentClient(path=chroma_path)
        try:
            client.delete_collection("rag_docs")
            print("✓ Cleared existing index")
        except Exception:
            pass

    paths = []

    if args.urls:
        paths.extend(args.urls)

    doc_dir = Path(args.dir)
    if doc_dir.exists():
        for ext in ["*.md", "*.txt", "*.html"]:
            paths.extend([str(p) for p in doc_dir.glob(ext)])
    
    if not paths:
        print(f"No documents found in {args.dir} and no URLs provided.")
        sys.exit(1)

    print(f"Ingesting {len(paths)} sources...")
    result = ingest_files(paths)

    print(f"\n✓ Ingested {result['ingested']} documents")
    print(f"✓ Created {result['chunks']} chunks")
    print(f"✓ Total chunks in store: {collection_count()}")
    
    if result.get("failed"):
        print(f"✗ Failed: {result['failed']}")

    print("\nSources indexed:")
    for src in result.get("sources", []):
        print(f"  - {src}")


if __name__ == "__main__":
    main()
