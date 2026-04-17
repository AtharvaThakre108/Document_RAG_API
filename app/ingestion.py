import os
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
        api_key=GEMINI_API_KEY,          # ← updated from google_api_key
    )

    print("Embedding chunks and storing in ChromaDB...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PERSIST_DIR,
        collection_name=COLLECTION_NAME,
    )

    print(f"Done. Total vectors stored: {vectorstore._collection.count()}")
    return vectorstore


def run_ingestion(pdf_dir: str = "./pdfs"):
    documents = load_pdfs(pdf_dir)
    chunks = split_documents(documents)
    vectorstore = build_vectorstore(chunks)
    return vectorstore


if __name__ == "__main__":
    run_ingestion()