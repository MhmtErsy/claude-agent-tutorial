"""
RAG 04 — Agentic RAG: retrieval as a tool the agent decides to use

Naive RAG (02) always retrieves, for every question, whether it helps or not.
Agentic RAG hands retrieval to the agent as a *tool* — exactly like the @tool
from example 02 in the main tutorial. Now the agent decides *whether* to search,
*what* query to use, and can even search more than once before answering.

This is the payoff of everything you've learned: RAG stops being a rigid
pipeline and becomes just another tool in the agent loop.

Run:
    python rag/04_agentic_rag.py
"""

import asyncio
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from claude_agent_sdk import (
    query,
    tool,
    create_sdk_mcp_server,
    ClaudeAgentOptions,
    AssistantMessage,
    TextBlock,
    ToolUseBlock,
)

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# --- build a small in-memory knowledge base -----------------------------------
KNOWLEDGE = [
    "Our company was founded in 2019 in Istanbul.",
    "The support team is available Monday to Friday, 9am to 6pm.",
    "Refunds are processed within 14 business days of the request.",
    "The Pro plan costs 49 USD per month and includes priority support.",
    "Data is stored encrypted at rest using AES-256.",
]

model = SentenceTransformer("all-MiniLM-L6-v2")
collection = chromadb.EphemeralClient().get_or_create_collection("knowledge_base")
collection.add(
    ids=[f"doc-{i}" for i in range(len(KNOWLEDGE))],
    documents=KNOWLEDGE,
    embeddings=model.encode(KNOWLEDGE).tolist(),
)


# --- retrieval exposed as a tool ---------------------------------------------
@tool("search_docs", "Search the company knowledge base for relevant passages", {"query": str})
async def search_docs(args):
    q = model.encode([args["query"]]).tolist()
    res = collection.query(query_embeddings=q, n_results=2)
    passages = res["documents"][0]
    text = "\n".join(f"- {p}" for p in passages) or "(no results)"
    return {"content": [{"type": "text", "text": text}]}


server = create_sdk_mcp_server(name="kb", version="1.0.0", tools=[search_docs])

options = ClaudeAgentOptions(
    mcp_servers={"kb": server},
    allowed_tools=["mcp__kb__search_docs"],
    system_prompt=(
        "You are a support assistant. When a question is about the company, "
        "use the search_docs tool to find the answer before responding. "
        "Answer only from what the tool returns."
    ),
)


async def ask(question: str):
    print(f"\nQ: {question}")
    async for message in query(prompt=question, options=options):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, ToolUseBlock):
                    print(f"   [tool] {block.name} {block.input}")
                elif isinstance(block, TextBlock):
                    print(f"A: {block.text}")


async def main():
    await ask("How much is the Pro plan and what does it include?")
    await ask("When can I reach support?")
    await ask("Destek birimine ne zaman ulaşabilirim?")


asyncio.run(main())
