import os
from dotenv import load_dotenv

load_dotenv()  # reads .env file into environment variables

# Gemini
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
EMBEDDING_MODEL = "gemini-embedding-001"   # Google's best embedding model
GENERATION_MODEL = "gemini-2.5-flash"           # fast, cheap, good enough for RAG

# Chunking
CHUNK_SIZE = 1000        # characters per chunk
CHUNK_OVERLAP = 200      # overlap between consecutive chunks to preserve context

# ChromaDB
CHROMA_PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "regulatory_docs"

# Retrieval
TOP_K_RESULTS = 5        # how many chunks to retrieve per query