"""
RAG 03 — A real vector database (Chroma) + chunking + persistence

Naive RAG (example 02) kept vectors in a Python list — fine for 6 docs, useless
for 6,000. A vector database stores embeddings and does fast similarity search
for you, and persists to disk so you index once and reuse.

Two new ideas here:
  * CHUNKING — real documents are long, so we split them into smaller passages
    before embedding. You retrieve chunks, not whole documents.
  * PERSISTENCE — Chroma saves the index under ./chroma_db, so the second run
    skips indexing entirely.

We still compute embeddings ourselves with sentence-transformers and hand them
to Chroma, so nothing is hidden behind a default.

Run:
    python rag/03_vector_db.py           # first run indexes, then queries
    python rag/03_vector_db.py           # second run reuses the saved index
"""

from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).resolve().parent
DB_PATH = HERE / "chroma_db"

# A few longer "documents" to show chunking.
DOCUMENTS = {
    "python.txt": (
        "Python is a high-level programming language created by Guido van Rossum "
        "and first released in 1991. It emphasizes code readability with "
        "significant indentation. Python supports multiple paradigms including "
        "procedural, object-oriented, and functional programming. It is widely "
        "used in data science, web development, and automation."
    ),
    "coffee.txt": (
        "Coffee is a brewed drink prepared from roasted coffee beans. The two "
        "most traded types are Arabica and Robusta. Arabica beans are sweeter "
        "and more aromatic, while Robusta is stronger and contains more caffeine. "
        "Espresso is made by forcing pressurized hot water through finely-ground "
        "coffee."
    ),
}

model = SentenceTransformer("all-MiniLM-L6-v2")


def chunk(text: str, size: int = 160, overlap: int = 40):
    """Split text into overlapping character windows.

    Overlap keeps sentences that straddle a boundary retrievable.
    (Character-based chunking is the simplest kind; real systems often chunk
    by sentences or tokens.)
    """
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start : start + size])
        start += size - overlap
    return chunks


def build_or_load():
    client = chromadb.PersistentClient(path=str(DB_PATH))
    collection = client.get_or_create_collection("docs")

    if collection.count() > 0:
        print(f"Reusing existing index ({collection.count()} chunks).\n")
        return collection

    print("Indexing documents (first run)...")
    ids, texts, metas = [], [], []
    for name, text in DOCUMENTS.items():
        for i, piece in enumerate(chunk(text)):
            ids.append(f"{name}-{i}")
            texts.append(piece)
            metas.append({"source": name})

    embeddings = model.encode(texts).tolist()
    collection.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metas)
    print(f"Indexed {len(texts)} chunks from {len(DOCUMENTS)} documents.\n")
    return collection


def search(collection, question: str, k: int = 2):
    q = model.encode([question]).tolist()
    res = collection.query(query_embeddings=q, n_results=k)
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        # Chroma returns distance (lower = closer); show it as-is.
        print(f"  [{meta['source']} · dist {dist:.3f}] {doc.strip()}")


def main():
    collection = build_or_load()

    for question in [
        "Who invented Python?",
        "What is the difference between Arabica and Robusta?",
    ]:
        print(f"Q: {question}")
        search(collection, question)
        print()


if __name__ == "__main__":
    main()
