# RAG Technical Documentation Assistant

This is an enterprise-grade Retrieval-Augmented Generation (RAG) engine designed to provide intelligent, context-aware answers over complex technical documentation. It utilizes an advanced graph-based workflow to ensure high accuracy, verify context relevance, and gracefully handle hallucinations.

---

## Key Features

- **Self-Corrective Routing:** Dynamically evaluates retrieved documents. If the context is insufficient, the engine autonomously rewrites the query and retries the search.
- **Hallucination Prevention:** Post-generation verification ensures the AI's response is strictly grounded in the ingested source material.
- **Premium User Interface:** Includes a sleek, modern frontend dashboard built for enterprise teams, featuring glassmorphism design and dark mode.
- **FastAPI Backend:** A highly concurrent, production-ready REST API for seamless integration into existing platforms.
- **Local Vector Processing:** Uses embedded, local models (`sentence-transformers`) for document vectorization to ensure privacy, speed, and zero latency on embeddings.
- **High-Performance Inference:** Powered natively by the Groq API for near-instantaneous LLM generation.

---

## Architecture Overview

The system orchestrates complex workflows using a state machine architecture:

1. **Query Analysis:** Inspects user intent, classifies the query type (e.g., conceptual, how-to, troubleshooting), and rewrites it to optimize vector search.
2. **Retrieval:** Performs semantic similarity searches against the embedded documentation database.
3. **Grading Pipeline:** Independently assesses each document chunk for relevance to the rewritten query.
4. **Adaptive Fallback:** If no relevant chunks are found, the engine loops back, rephrasing the question from a different angle to try again.
5. **Generation & Verification:** Synthesizes a grounded response with inline citations, followed by a strict hallucination check.

---

## Quickstart Guide

### 1. Installation

Clone the repository and install the required dependencies:

```bash
git clone https://github.com/Harg2411/rag-technical-documentation-assistant.git
cd rag_assistant
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configuration

The system requires a Groq API key for its high-speed inference engine. Obtain one at [console.groq.com](https://console.groq.com/keys).

Create a `.env` file in the root directory:

```env
GROQ_API_KEY=your_groq_api_key_here
```

### 3. Ingesting Knowledge

Before querying, the engine needs data. You can ingest the default documentation or your own custom files.

```bash
# Ingest local markdown or text files
python scripts/ingest_docs.py --dir ./docs

# Ingest directly from URLs
python scripts/ingest_docs.py --urls https://fastapi.tiangolo.com
```

### 4. Running the Engine

Start the backend API server:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Start the Streamlit UI Dashboard in a separate terminal:

```bash
streamlit run streamlit_app.py
```

Access the dashboard at **http://localhost:8501**.

---

## REST API Reference

The backend exposes a fully functional REST API.

### `POST /query`
Submit a natural language question.

**Request:**
```json
{
  "question": "How do I handle file uploads in FastAPI?"
}
```

**Response:**
```json
{
  "answer": "To handle file uploads in FastAPI, use `UploadFile` and `File` [1]...\n\n**Sources:**\n[1] docs/fastapi_docs.md",
  "query_type": "how-to",
  "sources": ["docs/fastapi_docs.md"]
}
```

### `POST /ingest`
Ingest files via multipart form data or provide comma-separated URLs.

### `GET /documents`
List all currently indexed documents in the vector database and their chunk counts.

---

## License

This project is licensed under the MIT License.
