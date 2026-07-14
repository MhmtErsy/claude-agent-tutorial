# RAG — from embeddings to agentic retrieval

Four steps that build up to Retrieval-Augmented Generation, continuing the same
"understand it before you abstract it" approach as the main tutorial.

> **The core idea of RAG:** the model can't know your private/latest data and it
> can't fit everything in context — so you *retrieve* the few relevant pieces and
> put them in the prompt. Examples 06 (memory) and 07 (web search) were two ways
> to get outside knowledge in; RAG is the third: search over *your own* documents.

## Extra dependencies

These examples add `sentence-transformers` (embeddings, runs locally & free) and
`chromadb` (a local vector database). They're already in `../requirements.txt`.

> **Note:** Anthropic doesn't provide first-party embeddings — you use a separate
> model. We use the open-source `all-MiniLM-L6-v2` (local, no API key) so you can
> *see* the vectors. In production you might use Voyage AI instead.

## Steps (run in order)

| # | File | Concept |
|---|------|---------|
| 1 | [`01_embeddings_intuition.py`](01_embeddings_intuition.py) | What an embedding is — cosine similarity by hand, no DB, no LLM. |
| 2 | [`02_naive_rag.py`](02_naive_rag.py) | The whole RAG idea in one file: retrieve → augment → generate. Just numpy. |
| 3 | [`03_vector_db.py`](03_vector_db.py) | A real vector DB (Chroma) + chunking + on-disk persistence. |
| 4 | [`04_agentic_rag.py`](04_agentic_rag.py) | **The payoff** — retrieval as a tool the agent decides to call. |

```bash
python rag/01_embeddings_intuition.py
python rag/02_naive_rag.py
python rag/03_vector_db.py
python rag/04_agentic_rag.py
```

Steps 2 and 4 generate answers through the Claude Agent SDK, so they use your
Max subscription via `../.env` — same auth as the rest of the repo.

## The arc

- **01** — meaning becomes geometry (similar text → nearby vectors).
- **02** — nearest vectors → prompt context → grounded answer.
- **03** — swap the Python list for a database that scales and persists.
- **04** — stop retrieving blindly; let the agent choose when and what to search.
