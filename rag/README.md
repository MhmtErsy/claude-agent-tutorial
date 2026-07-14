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

```bash
python rag/01_embeddings_intuition.py
python rag/02_naive_rag.py
python rag/03_vector_db.py
python rag/04_agentic_rag.py
```

Steps 2 and 4 generate answers through the Claude Agent SDK, so they use your
Max subscription via `../.env` — same auth as the rest of the repo.

---

### 1 — [`01_embeddings_intuition.py`](01_embeddings_intuition.py) · What an embedding actually is

No database, no LLM call — just a model and numpy. It turns 5 sentences into
384-number vectors and measures how close they are with **cosine similarity**
(dot product over the product of magnitudes; `+1.0` = identical direction,
`0.0` = unrelated, `-1.0` = opposite).

The point isn't the formula, it's the sentence *"A kitten is resting on the
rug"* scoring **+0.605** against the anchor *"The cat sat on the mat"* — two
sentences that share almost no words. Keyword search would call these
unrelated; embeddings capture the *meaning*, which is the entire reason RAG
works at all.

**Two things that surprise people the first time:**

- **The magnitude is lower than you'd expect.** A same-meaning-different-words
  pair lands around **0.6**, not 0.9+ — 0.9+ is reserved for near-identical
  phrasing. If you filter results with a threshold like "keep only 0.9+", you
  will silently throw away good matches. Calibrate on your own data before
  picking a cutoff.
- **Cosine vs. Euclidean distance give the same ranking here.** This model
  returns *unit-length* vectors (norm = 1.0 for every sentence), and for unit
  vectors the two metrics are related by
  `euclid = √(2 · (1 − cosine))` — so "nearest by angle" and "nearest by
  straight-line distance" agree. Cosine is still preferred for text because it
  ignores vector *magnitude* (which can reflect text length rather than
  meaning); it only matters once vectors aren't normalized. This comes back in
  step 3, where Chroma's default distance metric is Euclidean (L2), not cosine.

### 2 — [`02_naive_rag.py`](02_naive_rag.py) · The whole idea, in one file

This file *is* RAG, stripped to its three moving parts:

```
1. RETRIEVE  embed the question, cosine-compare it against every doc vector,
             keep the top k
2. AUGMENT   paste those documents into the prompt as "Context: ..."
3. GENERATE  ask Claude to answer using ONLY that context
```

Retrieval is the same math as step 1, just vectorized over all documents at
once (`doc_vectors @ q`) instead of comparing one pair at a time. Six toy
documents live in a plain Python list — no database yet, on purpose: this file
is meant to show the *architecture* with the least possible code around it.
Everything from step 3 onward is optimization on top of this same three-step
shape.

**The instruction "if the answer isn't in the context, say you don't know" is
a request, not a guarantee — and this is worth internalizing early:**

- `retrieve()` **never returns nothing.** `argsort` always returns the top-k
  closest documents, relevant or not. Asking *"What is the capital of Japan?"*
  against a knowledge base with zero Japan-related content still returns two
  documents — in our run, the Great Wall of China (score 0.194) and the
  Colosseum (0.134).
- Whether Claude actually says "I don't know" is a **model behavior**, not a
  property of the retrieval code. In our run it worked — the retrieved scores
  (0.194, 0.134) were so much lower than a real match (0.829 for the Eiffel
  Tower question) that Claude correctly recognized the context was irrelevant.
  But nothing in the code *guarantees* that; a semi-relevant document could
  tempt the model into a confident, wrong answer instead.
- **The production fix** is a similarity threshold in the retrieval code
  itself — e.g. drop any hit below `min_score=0.3` — so "nothing relevant
  found" becomes a fact the code establishes, not a hope the prompt expresses.
  This file leaves that out deliberately, to keep the retrieve→augment→generate
  shape visible without tuning parameters competing for attention.

### 3 — [`03_vector_db.py`](03_vector_db.py) · A real vector database

Two new ideas on top of step 2's Python list:

- **Chunking** — real documents are long, so they're split into overlapping
  character windows (`size=160, overlap=40`) before embedding. You retrieve
  *passages*, not whole documents. The overlap exists so a sentence that falls
  right on a chunk boundary doesn't get silently orphaned in the gap.
- **Persistence** — Chroma (`chromadb.PersistentClient`) writes the index to
  `rag/chroma_db/` on disk. The script checks `collection.count()` first: run
  it once and it embeds and indexes everything ("Indexing documents..."); run
  it again and it skips straight to querying ("Reusing existing index...") —
  no recomputation.

This is also where the cosine-vs-Euclidean note from step 1 becomes concrete:
Chroma's `dist` numbers you'll see in the output are squared Euclidean
distances by default (lower = closer), not cosine similarity (higher =
closer). Because the embedding model returns unit vectors, the *ranking* comes
out identical either way — but don't be confused if the numbers look
unfamiliar coming from step 1's cosine scores. You can switch the metric
explicitly with `metadata={"hnsw:space": "cosine"}` on the collection if you
want the same units throughout.

> `rag/chroma_db/` is git-ignored — it's a local cache, not something to
> commit. If you ever run a script from the repo root instead of `rag/`, watch
> for a stray `chroma_db/` appearing at the top level; it's harmless, just
> delete it (also git-ignored).

### 4 — [`04_agentic_rag.py`](04_agentic_rag.py) · Retrieval as a tool the agent decides to use

Steps 2–3 retrieve unconditionally — the code calls `retrieve()`/`query()` for
every question, whether it helps or not. This step hands retrieval to Claude
as a **tool**, the same `@tool` pattern as `02_first_tool.py` in the main
tutorial:

```python
@tool("search_docs", "Search the company knowledge base for relevant passages", {"query": str})
async def search_docs(args):
    q = model.encode([args["query"]]).tolist()   # note: Claude's own query, not the user's raw question
    res = collection.query(query_embeddings=q, n_results=2)
    ...
```

The difference from a pipeline is real, not cosmetic: Claude decides **whether**
to search, and composes **its own** search query rather than reusing the
user's literal wording — for *"When can I reach support?"* it searched for
`"support hours when can I reach support"`, a query it constructed itself. In
a multi-turn agent it could also search more than once if the first result
isn't enough — pipeline RAG can't do that.

**Instructions still aren't guarantees here either — same lesson as step 2, in
a new place.** The `system_prompt` says *"use the search_docs tool... before
responding."* In practice, Claude called the tool for every question, but for
*"When can I reach support?"* it first wrote a stray line — *"Let me look that
up for you!"* — before actually calling the tool. That's a visible trace of
the model momentarily leaning toward answering from its own general knowledge
(support hours being a common phrase pattern) before the instruction pulled it
back to the tool. Remove the `system_prompt` line entirely and try the same
questions — for a fact the model *couldn't* plausibly guess (the exact `$49`
Pro plan price) it will very likely still search, but for a generic-sounding
question it may skip the tool and answer confidently from pattern-matching
instead of your actual data.

You'll also see a `ToolSearch` call before `search_docs` in the output — that's
the Claude Agent SDK's own tool-schema lazy-loading (it doesn't send every
tool's full definition upfront), not something this example wrote. It's
orthogonal to the RAG decision itself.

---

## The arc

- **01** — meaning becomes geometry (similar text → nearby vectors), and a
  first lesson that raw similarity scores read lower than intuition expects.
- **02** — nearest vectors → prompt context → grounded answer, and a first
  lesson that "answer only from context" is a prompt instruction, not a
  retrieval guarantee.
- **03** — swap the Python list for a database that chunks, scales, and
  persists to disk.
- **04** — stop retrieving blindly; let the agent choose when and what to
  search — and watch the same "instructions aren't guarantees" lesson from
  step 2 show up again, now at the tool-use decision instead of the final
  answer.
