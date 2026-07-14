"""
RAG 02 — Naive RAG (no database yet)

This is the entire idea of RAG (Retrieval-Augmented Generation) in one file:

    1. RETRIEVE: embed a small set of documents, embed the question, and find
       the few documents closest to the question (cosine similarity).
    2. AUGMENT:  paste those documents into the prompt as context.
    3. GENERATE: let Claude answer using only that context.

No vector database — just a Python list and numpy. Get this working and you
understand 90% of RAG; everything after this is optimization (real DB,
chunking, scale).

Generation goes through the Claude Agent SDK, so it uses your Max subscription
(CLAUDE_CODE_OAUTH_TOKEN from ../.env) just like the other examples.

Run:
    python rag/02_naive_rag.py
"""

import asyncio
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from claude_agent_sdk import query, AssistantMessage, TextBlock

# token lives in the repo-root .env (one level up from this file)
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# --- our tiny "knowledge base" ------------------------------------------------
DOCUMENTS = [
    "The Eiffel Tower is located in Paris and was completed in 1889.",
    "The Great Wall of China is over 13,000 miles long.",
    "Mount Everest is the tallest mountain on Earth at 8,849 meters.",
    "The Colosseum in Rome could hold an estimated 50,000 spectators.",
    "The Amazon rainforest produces about 20% of the world's oxygen.",
    "Python was created by Guido van Rossum and released in 1991.",
]

model = SentenceTransformer("all-MiniLM-L6-v2")
doc_vectors = model.encode(DOCUMENTS)  # precompute embeddings once


def retrieve(question: str, k: int = 2):
    """Return the k documents most similar to the question."""
    q = model.encode([question])[0]
    # cosine similarity of q against every doc vector
    sims = doc_vectors @ q / (
        np.linalg.norm(doc_vectors, axis=1) * np.linalg.norm(q)
    )
    top = np.argsort(sims)[::-1][:k]
    return [(DOCUMENTS[i], float(sims[i])) for i in top]


async def answer(question: str):
    # 1) RETRIEVE
    hits = retrieve(question, k=2)
    print(f"Q: {question}")
    for doc, score in hits:
        print(f"   [retrieved {score:.3f}] {doc}")

    # 2) AUGMENT
    context = "\n".join(f"- {doc}" for doc, _ in hits)
    prompt = (
        "Answer the question using ONLY the context below. "
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}"
    )

    # 3) GENERATE
    async for message in query(prompt=prompt):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock):
                    print(f"A: {block.text}\n")


async def main():
    await answer("When was the Eiffel Tower finished?")
    await answer("Who created Python?")
    await answer("What is the capital of Japan?")  # not in our docs -> "don't know"


asyncio.run(main())
