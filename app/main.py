from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app.retriever import load_vectorstore, build_qa_chain, ask


# Global state — vectorstore and chain are loaded once at startup
# and reused across all requests. Loading them per-request would be
# extremely slow (disk read + model init every time).
vectorstore = None
qa_chain = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Code before 'yield' runs at startup.
    Code after 'yield' runs at shutdown.
    FastAPI's modern way to handle startup/shutdown logic.
    """
    global vectorstore, qa_chain
    print("Loading vectorstore and building QA chain...")
    vectorstore = load_vectorstore()
    qa_chain = build_qa_chain(vectorstore)
    print("Ready.")
    yield
    # cleanup on shutdown (nothing needed here for ChromaDB)


app = FastAPI(
    title="Document RAG API",
    description="Ask questions over RBI and GST regulatory documents",
    version="1.0.0",
    lifespan=lifespan,
)


class QuestionRequest(BaseModel):
    question: str


class CitationResponse(BaseModel):
    document: str
    page: int


class AnswerResponse(BaseModel):
    answer: str
    citations: list[CitationResponse]


@app.post("/ask", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        result = ask(qa_chain, request.question)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health():
    return {"status": "ok", "vectors_loaded": vectorstore._collection.count()}