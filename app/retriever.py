from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from app.config import (
    GEMINI_API_KEY,
    EMBEDDING_MODEL,
    GENERATION_MODEL,
    CHROMA_PERSIST_DIR,
    COLLECTION_NAME,
    TOP_K_RESULTS,
)


PROMPT_TEMPLATE = ChatPromptTemplate.from_template("""
You are an expert assistant specializing in Indian regulatory documents \
including RBI guidelines and GST regulations.

Answer the question using ONLY the context provided below.
If the answer is not found in the context, say exactly: \
"I could not find this information in the provided documents."
Do not make up information. Do not use external knowledge.
If referencing specific rules or sections, mention them explicitly.

Context:
{context}

Question: {question}
""")


def load_vectorstore() -> Chroma:
    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=GEMINI_API_KEY,          # ← updated from google_api_key
    )

    vectorstore = Chroma(
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )

    count = vectorstore._collection.count()
    if count == 0:
        raise RuntimeError(
            "ChromaDB is empty. Run ingestion first: python -m app.ingestion"
        )

    print(f"ChromaDB loaded. {count} vectors available.")
    return vectorstore


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def build_qa_chain(vectorstore: Chroma) -> dict:
    llm = ChatGoogleGenerativeAI(
        model=GENERATION_MODEL,
        api_key=GEMINI_API_KEY,          # ← updated from google_api_key
        temperature=0.1,
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K_RESULTS},
    )

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT_TEMPLATE
        | llm
        | StrOutputParser()
    )

    return {"chain": chain, "retriever": retriever}


def format_citations(source_documents: list[Document]) -> list:
    seen = set()
    citations = []

    for doc in source_documents:
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", 0)
        filename = source.split("/")[-1].split("\\")[-1]
        human_page = page + 1

        key = (filename, human_page)
        if key not in seen:
            seen.add(key)
            citations.append({"document": filename, "page": human_page})

    return citations


def ask(chain_bundle: dict, question: str) -> dict:
    chain = chain_bundle["chain"]
    retriever = chain_bundle["retriever"]

    answer = chain.invoke(question)
    source_documents = retriever.invoke(question)
    citations = format_citations(source_documents)

    return {"answer": answer, "citations": citations}