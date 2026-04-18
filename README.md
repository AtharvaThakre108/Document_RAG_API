# Document RAG API

Retrieval-Augmented Generation (RAG) system over Indian regulatory documents 
(RBI guidelines and GST regulations). Ask natural language questions and receive 
grounded answers with page-level source citations.

## Tech Stack

| Layer | Technology |
|---|---|
| API | FastAPI |
| Orchestration | LangChain 1.x (LCEL) |
| Vector Store | ChromaDB |
| Embeddings + Generation | Google Gemini API |
| Containerization | Docker |

## Architecture

PDF Documents → Recursive Text Chunking → Gemini Embeddings → ChromaDB
↓
User Query → Embed Query → Similarity Search → Gemini Generation → JSON Response
(with citations)

## API

### POST /ask
```json
{
  "question": "What are the GST rates for residential real estate?"
}
```
Response:
```json
{
  "answer": "...",
  "citations": [
    {"document": "gst_circular_2023.pdf", "page": 14}
  ]
}
```

### GET /health
Returns vectorstore status and loaded vector count.

## Running Locally

```bash
# 1. Install dependencies
python -m venv venv
source venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt

# 2. Add your Gemini API key
echo "GEMINI_API_KEY=your_key" > .env

# 3. Drop PDFs into /pdfs, then run ingestion
python -m app.ingestion

# 4. Start API
uvicorn app.main:app --reload --port 8000
```

## Running with Docker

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

- **Recursive chunking with overlap**: RBI/GST documents contain dense cross-references. 
  1000-character chunks with 200-character overlap prevent context loss at boundaries.
- **LCEL over legacy chains**: Uses LangChain Expression Language for the RAG pipeline 
  instead of deprecated `RetrievalQA`, following LangChain 1.x architecture.
- **Page-level citations**: Every answer includes source document and page number, 
  making answers verifiable against original documents.
- **Persistent vector store**: ChromaDB index survives container restarts via Docker 
  volume mounting — no re-ingestion needed on redeploy.