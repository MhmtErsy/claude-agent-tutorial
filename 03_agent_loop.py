"""
03 — The agent loop: multiple tools  (the most important idea)

With the Agent SDK the loop is built in. You give it several tools and a goal;
Claude Code calls them one after another until the job is done — you do NOT
write a `while` loop yourself.

For "(3 + 4) * 5" the agent will call add(3, 4), then multiply(7, 5), then
give the final answer. Watch the [tool] lines print in order as it decides.

(Compare this with the raw-API version, where you had to run the loop by hand:
model -> tool_use -> run tool -> return result -> repeat. Here that whole cycle
is handled for you.)

Run:
    export CLAUDE_CODE_OAUTH_TOKEN="...token from: claude setup-token..."
    python 03_agent_loop.py
"""

import asyncio

from dotenv import load_dotenv

from claude_agent_sdk import (
    query,
    tool,
    create_sdk_mcp_server,
    ClaudeAgentOptions,
    AssistantMessage,
    TextBlock,
    ToolUseBlock,
    ResultMessage,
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


async def main():
    async for message in query(
        prompt="What is (3 + 4) * 5? Use the tools.", options=options
    ):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, ToolUseBlock):
                    print(f"[tool] {block.name} {block.input}")
                elif isinstance(block, TextBlock):
                    print(block.text)
        elif isinstance(message, ResultMessage):
            print(f"\n[done] cost: ${message.total_cost_usd or 0:.4f}")


asyncio.run(main())
