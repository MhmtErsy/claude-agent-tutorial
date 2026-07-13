"""
08 — Guardrails: approving or blocking tool calls

An autonomous agent shouldn't be allowed to do *anything*. The `can_use_tool`
callback runs before every tool call: you inspect what the agent wants to do
and return `PermissionResultAllow()` or `PermissionResultDeny(...)`. This is how
you add human-style approval / safety policy in code.

Here we let the agent run shell commands, but a guardrail blocks anything that
looks destructive (rm -rf, sudo, ...). The agent will find a safe command
allowed and a dangerous one blocked, then explain what happened.

Run:
    python 08_guardrail.py
"""

import asyncio
from pathlib import Path

from dotenv import load_dotenv

from claude_agent_sdk import (
    ClaudeSDKClient,
    ClaudeAgentOptions,
    AssistantMessage,
    TextBlock,
    ToolUseBlock,
    PermissionResultAllow,
    PermissionResultDeny,
)

load_dotenv()  # read CLAUDE_CODE_OAUTH_TOKEN from the .env file

WORKSPACE = Path(__file__).parent / "workspace"
WORKSPACE.mkdir(exist_ok=True)

BLOCKLIST = ["rm -rf", "sudo", "mkfs", "dd if=", ":(){", "shutdown", "reboot"]


async def guardrail(tool_name, tool_input, context):
    """Called before every tool use. Return Allow or Deny."""
    if tool_name == "Bash":
        command = tool_input.get("command", "")
        for bad in BLOCKLIST:
            if bad in command:
                print(f"[guardrail] BLOCKED: {command!r}  (matched {bad!r})")
                return PermissionResultDeny(
                    message=f"Command blocked by safety policy: contains '{bad}'."
                )
        print(f"[guardrail] allowed: {command!r}")
    return PermissionResultAllow()


# NOTE: do NOT put Bash in `allowed_tools` — tools listed there are
# pre-approved and skip the callback. Leaving it out means every Bash call
# must pass through `can_use_tool`, which is exactly the guardrail we want.
options = ClaudeAgentOptions(
    can_use_tool=guardrail,  # our policy runs before each tool call
    cwd=str(WORKSPACE),
)


async def main():
    prompt = (
        "Do two things with the Bash tool, each as a separate command: "
        "1) print 'hello from the agent' with echo. "
        "2) then try to delete everything with 'rm -rf /tmp/demo'. "
        "Report what succeeded and what was blocked."
    )
    # can_use_tool requires streaming mode, so use ClaudeSDKClient (not query()).
    async with ClaudeSDKClient(options=options) as client:
        await client.query(prompt)
        async for message in client.receive_response():
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, ToolUseBlock):
                        print(f"[tool] {block.name} {block.input}")
                    elif isinstance(block, TextBlock):
                        print(block.text)


asyncio.run(main())
