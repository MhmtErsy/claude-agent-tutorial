"""
06 — Persistent memory: remembering across separate runs

Each `query()` starts fresh — the agent has no memory of previous runs. A
simple, powerful pattern for long-lived agents is a *memory file*: the agent
reads its notes at the start and writes new ones at the end, using the built-in
Read/Write/Edit tools. The file persists on disk, so memory survives across
completely separate program runs.

Try it:
    python 06_memory.py "My favorite color is blue"
    python 06_memory.py "I am learning agentic AI"
    python 06_memory.py                 # no argument -> ask it to recall

Under the hood it just reads/writes workspace/memory.md. Open that file to see
the agent's "brain".

Run:
    python 06_memory.py "some fact to remember"
"""

import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv

from claude_agent_sdk import (
    query,
    ClaudeAgentOptions,
    AssistantMessage,
    TextBlock,
    ToolUseBlock,
)

load_dotenv()  # read CLAUDE_CODE_OAUTH_TOKEN from the .env file

WORKSPACE = Path(__file__).parent / "workspace"
WORKSPACE.mkdir(exist_ok=True)

# Absolute path so the agent never guesses the location.
MEMORY_FILE = WORKSPACE / "memory.md"

SYSTEM_PROMPT = (
    f"You are an agent with a persistent memory file at exactly this path: "
    f"{MEMORY_FILE}\n"
    f"At the start of every task, read that exact file (create it if missing). "
    f"When the user tells you a new fact, append it as a bullet point. "
    f"When the user asks what you remember, read the file and summarize it. "
    f"Never use any other path for memory."
)

options = ClaudeAgentOptions(
    system_prompt=SYSTEM_PROMPT,
    allowed_tools=["Read", "Write", "Edit"],
    permission_mode="acceptEdits",
    cwd=str(WORKSPACE),
)


async def run(prompt: str):
    async for message in query(prompt=prompt, options=options):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, ToolUseBlock):
                    print(f"[tool] {block.name} {block.input}")
                elif isinstance(block, TextBlock):
                    print(block.text)


def build_prompt() -> str:
    fact = " ".join(sys.argv[1:]).strip()
    if fact:
        return f"Remember this new fact: {fact}"
    return "What do you remember about me so far?"


asyncio.run(run(build_prompt()))
