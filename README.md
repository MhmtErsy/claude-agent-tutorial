# Claude Agent Tutorial

Four small, hands-on examples that build up from a single model call to a
multi-turn agent. They use the **Claude Agent SDK** (`claude-agent-sdk`), which
runs on top of Claude Code and authenticates with your **Claude Max
subscription** — no separate pay-per-token API billing.

The core idea of agentic AI is the same throughout:

> **model → asks for a tool → the SDK runs it → result goes back → loop**

With this SDK the loop is handled for you — you define tools and a goal, and
Claude Code drives the tool-calling loop.

## Requirements

- **Node.js** and the **Claude Code CLI** (`claude`) installed — the SDK talks to it under the hood.
- A **Claude Max/Pro subscription**, authenticated via a setup token.

## Setup

```bash
# 1. Create the venv and install deps
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. Generate a long-lived token from your subscription (interactive, opens a browser)
claude setup-token              # prints an sk-ant-oat... value

# 3. Put the token in a .env file (read automatically by every script)
cp .env.example .env
#   then edit .env and paste your token into CLAUDE_CODE_OAUTH_TOKEN
```

Each script calls `load_dotenv()` (from `python-dotenv`), so the token in
`.env` is picked up automatically — no need to `export` it every session.
`.env` is git-ignored, so your token never gets committed.

> **Why not `ANTHROPIC_API_KEY`?** That variable is for the metered public API
> (billed separately from Max). The token from `claude setup-token` is a
> Claude Code OAuth token and must be set as `CLAUDE_CODE_OAUTH_TOKEN`.

## Examples (run in order)

| # | File | Concept |
|---|------|---------|
| 1 | [`01_basic_call.py`](01_basic_call.py) | A single `query()` — one prompt, one answer. The warm-up. |
| 2 | [`02_first_tool.py`](02_first_tool.py) | One custom tool via `@tool` + an in-process MCP server. |
| 3 | [`03_agent_loop.py`](03_agent_loop.py) | **The agent loop** — multiple tools, driven automatically. ⭐ |
| 4 | [`04_multi_turn.py`](04_multi_turn.py) | `ClaudeSDKClient` — a conversation that remembers earlier turns. |
| 5 | [`05_builtin_tools.py`](05_builtin_tools.py) | Built-in tools (Read/Write) — the agent works with real files. |
| 6 | [`06_memory.py`](06_memory.py) | Persistent memory — a memory file that survives across runs. |
| 7 | [`07_web_search.py`](07_web_search.py) | The `WebSearch` tool — live information from the web. |
| 8 | [`08_guardrail.py`](08_guardrail.py) | `can_use_tool` — approve/deny each tool call (safety policy). |
| 9 | [`09_session_resume.py`](09_session_resume.py) | Resume a past conversation by `session_id`. |

```bash
python 01_basic_call.py
python 02_first_tool.py
python 03_agent_loop.py
python 04_multi_turn.py
python 05_builtin_tools.py
python 06_memory.py "My favorite color is blue"   # store
python 06_memory.py                               # recall
python 07_web_search.py
python 08_guardrail.py
python 09_session_resume.py
```

Examples 5–6 write into a git-ignored `workspace/` folder so they never touch
the rest of your project.

### Two gotchas worth remembering

- **`can_use_tool` needs streaming mode** — use `ClaudeSDKClient`, not `query()`
  (see 08).
- **Tools in `allowed_tools` are pre-approved and skip `can_use_tool`.** To gate
  a tool with your guardrail, leave it *out* of `allowed_tools` (see 08).

## Key ideas

- **`query(prompt, options)`** — one-shot. Returns an async stream of messages
  (`AssistantMessage`, `ResultMessage`, …). Inspect `.content` blocks
  (`TextBlock`, `ToolUseBlock`).
- **`@tool(name, description, schema)`** — turns an async Python function into a
  tool. It returns `{"content": [{"type": "text", "text": ...}]}`.
- **`create_sdk_mcp_server(...)` + `allowed_tools`** — expose your tools. Each is
  addressed as `mcp__<server>__<tool>`.
- **`ClaudeSDKClient`** — a persistent session for multi-turn conversations.

## Key options you'll reach for

- **`allowed_tools`** — which built-in tools the agent may use (`Read`, `Write`,
  `Edit`, `Bash`, `Glob`, `Grep`, `WebSearch`, …) plus your `mcp__*` tools.
- **`permission_mode`** — `default` asks before risky actions; `acceptEdits`
  auto-approves file edits; `bypassPermissions` approves everything (use with care).
- **`cwd`** — the working directory the agent operates in. Point it at a sandbox
  folder to contain file operations.
- **`system_prompt`** — set the agent's role, rules, and durable instructions.

## RAG — retrieval-augmented generation

Once the agent basics click, continue with [`rag/`](rag/): a four-step path from
**embeddings → naive RAG → a vector database → agentic RAG**, in the same
run-it-and-see style. See [`rag/README.md`](rag/README.md).

```bash
python rag/01_embeddings_intuition.py
python rag/02_naive_rag.py
python rag/03_vector_db.py
python rag/04_agentic_rag.py
```

## Next steps

- Subagents — delegate parts of a task to specialized child agents.
- Hooks (`PreToolUse`, `PostToolUse`, …) for logging and richer policies.
- MCP servers — connect external tools (GitHub, Slack, databases) via `mcp_servers`.
