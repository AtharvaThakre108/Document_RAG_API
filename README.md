# Document RAG API

A production-grade Retrieval-Augmented Generation (RAG) system built over 
Indian regulatory documents — RBI Master Circulars and GST revenue reports. 
Accepts natural language questions and returns grounded answers with 
page-level source citations.

## Architecture

PDF Documents
↓
Recursive Text Chunking (1000 chars, 200 overlap)
↓
Gemini Embeddings (gemini-embedding-001)
↓
ChromaDB Vector Store (persisted on disk)
↓
Query → Similarity Search → Top-5 Chunks
↓
Gemini Generation (gemini-2.5-flash) → Answer + Citations
↓
FastAPI JSON Response

## Tech Stack

| Layer            | Technology                  |
|------------------|-----------------------------|
| API Framework    | FastAPI                     |
| LLM Orchestration| LangChain 1.x (LCEL)        |
| Vector Store     | ChromaDB                    |
| Embeddings       | Gemini gemini-embedding-001 |
| Generation       | Gemini gemini-2.5-flash     |
| Containerization | Docker                      |

## API Endpoints

### `POST /ask`
```json
Request:
{
  "question": "What are the KYC norms for banks?"
}

Response:
{
  "answer": "Based on the provided context...",
  "citations": [
    {"document": "rbi_master_circular.pdf", "page": 4},
    {"document": "rbi_annual_report.pdf", "page": 288}
  ]
}
```

### `GET /health`
```json
{"status": "ok", "vectors_loaded": 1483}
```

## Setup and Running

### Local

```bash
# Clone and install
git clone https://github.com/yourusername/document-rag-api
cd document-rag-api
python -m venv venv
source venv/Scripts/activate  # Windows Git Bash
pip install -r requirements.txt

# Configure
cp .env.example .env
# Add your Gemini API key to .env

# Add PDFs to /pdfs, then ingest
python -m app.ingestion

# Start API
uvicorn app.main:app --reload --port 8000
```

### Docker

```bash
docker build -t document-rag-api .

docker run -d \
  -p 8000:8000 \
  -v "${PWD}/chroma_db:/app/chroma_db" \
  -v "${PWD}/pdfs:/app/pdfs" \
  --env-file .env \
  document-rag-api
```

## Design Decisions

**Recursive chunking over fixed-size:** RBI and GST documents contain dense 
cross-references and multi-clause sentences. `RecursiveCharacterTextSplitter` 
attempts splits at paragraph boundaries first, preserving semantic coherence 
better than naive character splits.

**200-character overlap:** Ensures sentences that span chunk boundaries appear 
in both adjacent chunks. Prevents retrieval misses on cross-boundary content.

**LCEL over legacy chains:** Uses LangChain Expression Language instead of 
the deprecated `RetrievalQA`. Cleaner composition, compatible with 
LangChain 1.x architecture.

**Retriever runs twice per query:** Generation chain and citation extraction 
use separate retriever invocations. This is intentional — LCEL chains do not 
expose intermediate documents, so the retriever is called again post-generation 
to fetch source metadata for citations.

**Batched ingestion with resume:** Free-tier Gemini embedding API is capped 
at 1000 requests/day. Ingestion processes chunks in batches of 80 with 65-second 
pauses, and resumes from the last stored chunk if interrupted — no duplicate 
vectors on retry.

**Docker volume mounts for persistence:** ChromaDB index and PDFs live outside 
the container. Redeploying or rebuilding the image does not require 
re-ingestion.