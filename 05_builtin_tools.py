"""
05 — Built-in tools: working with real files

So far our tools were custom Python functions. But Claude Code ships with a set
of powerful *built-in* tools (Read, Write, Edit, Bash, Glob, Grep, WebSearch,
...). You enable them by name in `allowed_tools` — no @tool needed.

Here the agent writes a real file, reads it back, and reports on it. To avoid
touching the rest of your project, we point the agent at a dedicated
`workspace/` folder via `cwd`, and use `permission_mode="acceptEdits"` so file
writes are auto-approved instead of prompting.

Run:
    python 05_builtin_tools.py
    cat workspace/turkey.txt        # see what the agent created
"""

import asyncio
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

# A sandbox folder so the agent only touches files here.
WORKSPACE = Path(__file__).parent / "workspace"
WORKSPACE.mkdir(exist_ok=True)

options = ClaudeAgentOptions(
    allowed_tools=["Read", "Write"],   # built-in tools, enabled by name
    permission_mode="acceptEdits",     # auto-approve file writes
    cwd=str(WORKSPACE),                # confine file ops to workspace/
)


async def main():
    prompt = (
        "Write a poem about Türkiye to a file named turkey.txt. "
        "Then read the file back and tell me how many lines it has."
    )
    async for message in query(prompt=prompt, options=options):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, ToolUseBlock):
                    print(f"[tool] {block.name} {block.input}")
                elif isinstance(block, TextBlock):
                    print(block.text)


asyncio.run(main())
