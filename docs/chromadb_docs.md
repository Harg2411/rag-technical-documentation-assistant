# ChromaDB Documentation

## Introduction

ChromaDB is an open-source AI-native embedding database. It makes it easy to build LLM applications by storing, querying, and managing embeddings and associated metadata.

## Installation

```bash
pip install chromadb
```

## Quick Start

```python
import chromadb

# Create a persistent client
client = chromadb.PersistentClient(path="./chroma_db")

# Create or get a collection
collection = client.get_or_create_collection(
    name="my_documents",
    metadata={"hnsw:space": "cosine"}  # use cosine similarity
)
```

## Adding Documents

```python
collection.add(
    documents=["This is document 1", "This is document 2"],
    metadatas=[{"source": "file1.txt"}, {"source": "file2.txt"}],
    ids=["doc1", "doc2"]
)
```

## Querying

```python
results = collection.query(
    query_texts=["What is LangChain?"],
    n_results=5,
    include=["documents", "metadatas", "distances"]
)
```

## Embeddings

You can provide your own embeddings or use built-in embedding functions:

```python
from chromadb.utils import embedding_functions

# Sentence Transformers
ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="BAAI/bge-small-en-v1.5"
)

collection = client.get_or_create_collection(
    name="docs",
    embedding_function=ef
)
```

## Filtering

Use `where` for metadata filtering:

```python
results = collection.query(
    query_texts=["python tutorial"],
    n_results=3,
    where={"source": {"$in": ["file1.txt", "file2.txt"]}}
)
```

## Updating and Deleting

```python
# Update
collection.update(ids=["doc1"], documents=["Updated content"])

# Delete
collection.delete(ids=["doc1"])
collection.delete(where={"source": "file1.txt"})
```

## Integration with LangChain

ChromaDB integrates directly with LangChain:

```python
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

vectorstore = Chroma(
    collection_name="rag_docs",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# Add documents
vectorstore.add_documents(docs)

# Similarity search
results = vectorstore.similarity_search("query", k=5)

# MMR search (maximal marginal relevance — reduces redundancy)
results = vectorstore.max_marginal_relevance_search("query", k=5, fetch_k=20)
```

## Performance Tips

- Use `cosine` distance metric for normalized embeddings (like BGE models)
- Index size grows with number of documents; HNSW parameters control speed/accuracy tradeoff
- Persistent client saves to disk automatically; no explicit `.persist()` needed in v0.4+
- Use `batch_size` when adding large numbers of documents

## Collections API

```python
# List all collections
client.list_collections()

# Delete a collection
client.delete_collection("my_collection")

# Count items
collection.count()

# Get items with filter
collection.get(where={"source": "file1.txt"}, include=["documents", "metadatas"])
```
