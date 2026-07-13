"""
07 — Web search: giving the agent live information

The model's knowledge has a training cutoff. The built-in `WebSearch` tool lets
the agent look things up on the live web and answer from real results — you
enable it by name in `allowed_tools`, just like Read/Write in example 05.

Run:
    python 07_web_search.py
"""

import asyncio

from dotenv import load_dotenv

from claude_agent_sdk import (
    query,
    ClaudeAgentOptions,
    AssistantMessage,
    TextBlock,
    ToolUseBlock,
)

load_dotenv()  # read CLAUDE_CODE_OAUTH_TOKEN from the .env file

options = ClaudeAgentOptions(
    allowed_tools=["WebSearch"],
)


async def main():
    prompt = (
        "Search the web and tell me: what is the best place to visit in Türkiye"
        "Answer in one sentence with the district and city name."
    )
    async for message in query(prompt=prompt, options=options):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, ToolUseBlock):
                    print(f"[tool] {block.name} {block.input}")
                elif isinstance(block, TextBlock):
                    print(block.text)


asyncio.run(main())
