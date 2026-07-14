"""
RAG 01 — Embeddings intuition (no database, no LLM)

Before any vector DB or RAG pipeline, you need a feel for what an *embedding*
is: a model that turns a piece of text into a vector (here, 384 numbers) such
that texts with similar *meaning* end up close together in that space.

"Close" is measured with cosine similarity: 1.0 = identical direction,
0.0 = unrelated, -1.0 = opposite. We compute it by hand here so nothing is
hidden.

Run:
    python rag/01_embeddings_intuition.py

(First run downloads a small ~90MB model; later runs are instant.)
"""

import numpy as np
from sentence_transformers import SentenceTransformer

# A small, fast, standard embedding model (384 dimensions).
model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "The cat sat on the mat.",
    "A kitten is resting on the rug.",     # same meaning as #0, different words
    "Python is a great programming language.",
    "I love writing code in Python.",      # same topic as #2
    "The weather in Istanbul is rainy.",   # unrelated to all of the above
]

# encode() returns one vector per sentence: shape (5, 384)
vectors = model.encode(sentences)
print(f"Each sentence -> a vector of {vectors.shape[1]} numbers\n")


def cosine(a, b):
    """Cosine similarity between two vectors: dot / (|a| * |b|)."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# Compare sentence #0 ("cat on mat") against every other sentence.
anchor = 0
print(f'Anchor: "{sentences[anchor]}"\n')
scores = [(cosine(vectors[anchor], vectors[i]), sentences[i]) for i in range(len(sentences))]
for score, text in sorted(scores, reverse=True):
    print(f"  {score:+.3f}   {text}")

print(
    "\nNotice: the 'kitten on the rug' sentence scores highest even though it "
    "shares almost no words — that's meaning, not keyword matching. That is the "
    "whole reason RAG works."
)
