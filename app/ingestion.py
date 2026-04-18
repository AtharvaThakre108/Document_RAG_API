import os
import time
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from app.config import (
    GEMINI_API_KEY,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    CHROMA_PERSIST_DIR,
    COLLECTION_NAME,
)

BATCH_SIZE = 80
SLEEP_SECONDS = 65


def load_pdfs(pdf_dir: str) -> list:
    all_documents = []
    pdf_files = [f for f in os.listdir(pdf_dir) if f.endswith(".pdf")]

    if not pdf_files:
        raise ValueError(f"No PDFs found in {pdf_dir}")

    for filename in pdf_files:
        filepath = os.path.join(pdf_dir, filename)
        print(f"Loading: {filename}")
        loader = PyPDFLoader(filepath)
        documents = loader.load()
        all_documents.extend(documents)
        print(f"  → {len(documents)} pages loaded")

    print(f"\nTotal pages loaded: {len(all_documents)}")
    return all_documents


def split_documents(documents: list) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"Total chunks after splitting: {len(chunks)}")
    return chunks


def build_vectorstore(chunks: list) -> Chroma:
    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=GEMINI_API_KEY,
    )

    # Open or create the ChromaDB collection
    vectorstore = Chroma(
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )

    already_stored = vectorstore._collection.count()

    if already_stored >= len(chunks):
        print(f"All {len(chunks)} chunks already embedded. Nothing to do.")
        return vectorstore

    if already_stored > 0:
        print(f"Resuming from chunk {already_stored} ({already_stored} already stored).")

    # Skip chunks that are already in ChromaDB
    remaining_chunks = chunks[already_stored:]
    total_remaining = len(remaining_chunks)
    batches = [
        remaining_chunks[i:i + BATCH_SIZE]
        for i in range(0, total_remaining, BATCH_SIZE)
    ]

    print(f"Chunks remaining: {total_remaining}")
    print(f"Batches to process: {len(batches)}")
    print(f"Estimated time: ~{len(batches) * SLEEP_SECONDS // 60} min {(len(batches) * SLEEP_SECONDS) % 60} sec\n")

    for idx, batch in enumerate(batches):
        global_batch_num = (already_stored // BATCH_SIZE) + idx + 1
        total_batches = (len(chunks) + BATCH_SIZE - 1) // BATCH_SIZE

        print(f"[{global_batch_num}/{total_batches}] Embedding {len(batch)} chunks...")
        vectorstore.add_documents(batch)
        print(f"  → Done. Total stored so far: {vectorstore._collection.count()}")

        if idx < len(batches) - 1:
            print(f"  → Rate limit pause: {SLEEP_SECONDS}s...")
            time.sleep(SLEEP_SECONDS)

    print(f"\nIngestion complete. Total vectors stored: {vectorstore._collection.count()}")
    return vectorstore


def run_ingestion(pdf_dir: str = "./pdfs"):
    documents = load_pdfs(pdf_dir)
    chunks = split_documents(documents)
    vectorstore = build_vectorstore(chunks)
    return vectorstore


if __name__ == "__main__":
    run_ingestion()