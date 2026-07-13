"""
04 — Multi-turn conversation: keeping context across turns

`query()` is one-shot. For a back-and-forth agent that remembers earlier turns,
use `ClaudeSDKClient`. You send messages with `.query(...)` and read each reply
with `.receive_response()`, all inside one `async with` session — the agent
keeps its context (and its tools) between turns.

Here the calculator agent from example 03 answers a first question, then a
follow-up that only makes sense if it remembered the first answer.

Run:
    export CLAUDE_CODE_OAUTH_TOKEN="...token from: claude setup-token..."
    python 04_multi_turn.py
"""

import asyncio

from dotenv import load_dotenv

from claude_agent_sdk import (
    ClaudeSDKClient,
    tool,
    create_sdk_mcp_server,
    ClaudeAgentOptions,
    AssistantMessage,
    TextBlock,
    ToolUseBlock,
)

load_dotenv()  # read CLAUDE_CODE_OAUTH_TOKEN from the .env file


@tool("add", "Add two numbers", {"a": float, "b": float})
async def add(args):
    return {"content": [{"type": "text", "text": str(args["a"] + args["b"])}]}


@tool("multiply", "Multiply two numbers", {"a": float, "b": float})
async def multiply(args):
    return {"content": [{"type": "text", "text": str(args["a"] * args["b"])}]}


server = create_sdk_mcp_server(name="calc", version="1.0.0", tools=[add, multiply])

options = ClaudeAgentOptions(
    mcp_servers={"calc": server},
    allowed_tools=["mcp__calc__add", "mcp__calc__multiply"],
)


async def print_reply(client):
    """Drain one turn's messages and print tool calls + text."""
    async for message in client.receive_response():
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, ToolUseBlock):
                    print(f"[tool] {block.name} {block.input}")
                elif isinstance(block, TextBlock):
                    print(block.text)


async def main():
    async with ClaudeSDKClient(options=options) as client:
        print("--- turn 1 ---")
        await client.query("What is 3 + 4? Use the tools.")
        await print_reply(client)

        print("\n--- turn 2 (needs memory of turn 1) ---")
        await client.query("Now multiply that result by 5.")
        await print_reply(client)


asyncio.run(main())
