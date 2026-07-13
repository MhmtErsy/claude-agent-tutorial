"""
02 — The first tool: giving the agent a "capability"

We define a `get_weather` tool with the @tool decorator and expose it through
an in-process MCP server. The model decides *when* to call it; the Agent SDK
runs our Python function and feeds the result back automatically.

Custom tool functions are async, take a single `args` dict, and return a dict
with a `content` list (the same content-block shape the API uses).

Tool naming: an SDK MCP tool is addressed as `mcp__<server>__<tool>`, so our
tool is `mcp__weather__get_weather`. It must be listed in `allowed_tools`.

Run:
    export CLAUDE_CODE_OAUTH_TOKEN="...token from: claude setup-token..."
    python 02_first_tool.py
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
)

load_dotenv()  # read CLAUDE_CODE_OAUTH_TOKEN from the .env file


@tool("get_weather", "Get the current weather for a city", {"city": str})
async def get_weather(args):
    fake_db = {"Istanbul": "18C partly cloudy", "Ankara": "12C sunny"}
    result = fake_db.get(args["city"], "no data")
    return {"content": [{"type": "text", "text": result}]}


server = create_sdk_mcp_server(name="weather", version="1.0.0", tools=[get_weather])

options = ClaudeAgentOptions(
    mcp_servers={"weather": server},
    allowed_tools=["mcp__weather__get_weather"],
)


async def main():
    async for message in query(
        prompt="What is the weather in Istanbul?", options=options
    ):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock):
                    print(block.text)


asyncio.run(main())
