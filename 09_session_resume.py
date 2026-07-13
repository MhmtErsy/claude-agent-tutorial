"""
09 — Session resume: continuing a conversation later

Example 04 kept context alive inside one `ClaudeSDKClient` session. But what if
you want to end the program, come back later, and continue where you left off?

Every run has a `session_id` (found on the final `ResultMessage`). Pass it as
`resume=<session_id>` on a later `query()` and the agent picks up the full prior
conversation — even in a brand-new process.

This script does it end to end: turn 1 tells the agent a fact and captures the
session id; turn 2 starts a *fresh* query that resumes that session and recalls
the fact. In a real app you'd persist the session id (e.g. to a file) between
runs — here we keep it in a variable for clarity.

Run:
    python 09_session_resume.py
"""

import asyncio

from dotenv import load_dotenv

from claude_agent_sdk import (
    query,
    ClaudeAgentOptions,
    AssistantMessage,
    TextBlock,
    ResultMessage,
)

load_dotenv()  # read CLAUDE_CODE_OAUTH_TOKEN from the .env file


async def ask(prompt: str, options: ClaudeAgentOptions):
    """Run one query, print the text, and return the session_id."""
    session_id = None
    async for message in query(prompt=prompt, options=options):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock):
                    print(block.text)
        elif isinstance(message, ResultMessage):
            session_id = message.session_id
    return session_id


async def main():
    print("--- turn 1: state a fact ---")
    session_id = await ask(
        "My name is Mehmet and I love the color blue. Just acknowledge briefly.",
        ClaudeAgentOptions(),
    )
    print(f"\n[captured session_id: {session_id}]")

    print("\n--- turn 2: NEW query, resuming that session ---")
    await ask(
        "What is my name and favorite color?",
        #ClaudeAgentOptions(), # Does not remember who am I and what is my fav color
        ClaudeAgentOptions(resume=session_id), # Recognizes me
    )


asyncio.run(main())
