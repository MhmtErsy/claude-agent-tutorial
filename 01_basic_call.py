"""
01 — The basics: a single call (not an "agent" yet, just a warm-up)

This uses the Claude Agent SDK, which runs on top of Claude Code and
authenticates with your Max subscription (via the token from
`claude setup-token`). No separate API billing.

At the heart of every agent is a single model turn. `query()` sends one prompt
and streams back messages. What makes an agent an "agent" is that it can use
tools and loop over its own decisions (see 02, 03, 04).

Run:
    export CLAUDE_CODE_OAUTH_TOKEN="...token from: claude setup-token..."
    python 01_basic_call.py
"""

import asyncio

from dotenv import load_dotenv

from claude_agent_sdk import query, AssistantMessage, TextBlock

load_dotenv()  # read CLAUDE_CODE_OAUTH_TOKEN from the .env file


async def main():
    async for message in query(prompt="What is agentic AI in one sentence?"):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock):
                    print(block.text)


asyncio.run(main())
