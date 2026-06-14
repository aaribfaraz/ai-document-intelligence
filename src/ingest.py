import os
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

VECTOR_DB_PATH = "./vector_store"
DOCS_PATH = "./docs"

def load_documents(docs_path: str) -> list:
    documents = []
    for file in Path(docs_path).rglob("*"):
        if file.suffix == ".pdf":
            loader = PyPDFLoader(str(file))
            documents.extend(loader.load())
        elif file.suffix == ".txt":
            loader = TextLoader(str(file), encoding="utf-8")
            documents.extend(loader.load())
    print(f"Loaded {len(documents)} document pages from {docs_path}")
    return documents

def chunk_documents(documents: list) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")
    return chunks

def embed_and_store(chunks: list) -> Chroma:
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=VECTOR_DB_PATH,
    )
    print(f"Stored {len(chunks)} chunks in ChromaDB at {VECTOR_DB_PATH}")
    return vector_store

def run_ingestion():
    docs = load_documents(DOCS_PATH)
    if not docs:
        print("No documents found. Add PDFs or .txt files to the /docs folder.")
        return
    chunks = chunk_documents(docs)
    embed_and_store(chunks)
    print("Ingestion complete.")

if __name__ == "__main__":
    run_ingestion()
