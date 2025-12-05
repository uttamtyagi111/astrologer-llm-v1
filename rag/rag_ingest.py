# rag/rag_ingest.py
import os
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from glob import glob
import ujson as json

CHROMA_DIR = os.environ.get("CHROMA_DIR", "./rag/chroma_db")
EMBED_MODEL = "all-MiniLM-L6-v2"  # light and fast
DOCS_FOLDER = "./rag/docs"

client = chromadb.Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory=CHROMA_DIR))
collection = client.get_or_create_collection("astrology_docs")

embedder = SentenceTransformer(EMBED_MODEL)

def load_docs(folder):
    docs = []
    metadata = []
    for path in glob(folder + "/*.txt"):
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
            docs.append(text)
            metadata.append({"source": os.path.basename(path)})
    return docs, metadata

if __name__ == "__main__":
    docs, meta = load_docs(DOCS_FOLDER)
    embeddings = embedder.encode(docs, show_progress_bar=True)
    collection.add(documents=docs, metadatas=meta, ids=[f"doc{i}" for i in range(len(docs))], embeddings=embeddings)
    client.persist()
    print("Ingested", len(docs), "docs into Chroma at", CHROMA_DIR)
