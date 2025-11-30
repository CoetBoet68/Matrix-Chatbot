from __future__ import annotations

import streamlit as st


def render_chat_help_panel() -> None:
    st.markdown("### How this chat works")

    st.markdown(
        """
This page lets you talk to a Matrix-aware assistant with optional RAG over your own Chroma collections,
GitHub read-only tools (MCP), and Matrix homeserver tools (MCP).

#### 1. Basics

- **Chat history** is stored per conversation in SQLite (`chat_history.db`).
- You can:
  - Switch between chats in the left sidebar.
  - Rename or delete chats.
  - Export a chat as JSON, CSV, or PDF.

Each message pair:
- Stores latency, tools used, model, and cost metadata.
- Feeds into the *Chat Analytics* page via the sidebar.

#### 2. Sidebar – Chats

- **Select a chat**: switch between existing conversations.
- **New chat**: starts a fresh thread with empty history.
- **Rename current chat**: changes the display title only.
- **Delete current chat**: removes the chat and its messages from storage.

#### 3. Sidebar – Export

- **Format**: choose between:
  - `json` – raw message rows plus metadata.
  - `csv` – tabular export (`created_at`, `role`, `content`, `metadata` JSON).
  - `pdf` – printable transcript, if `reportlab` is installed.
- **Download export**: streams the selected format for the current chat.

#### 4. Sidebar – Analytics

- **Open Chat Analytics**:
  - Shows global latency, error rate, and cost.
  - Shows per-chat latency, tool usage, and cost breakdown by model.
  - Uses the metadata stored for each assistant reply.

#### 5. Sidebar – Chat Settings

**Back to home**

- `◀ Back to home` returns to the app home page (e.g. landing / navigation view).

**Chroma + RAG**

- **Chroma persist directory**:
  - Filesystem path where your Chroma server stores collections.
- **Chroma collection**:
  - Populated automatically from that directory.
  - You must have already embedded a collection for it to show up.
- **Enable Matrix RAG tool**:
  - When enabled, the agent can call a RAG tool that queries the selected collection.
  - Retrieval is typically grounded on Matrix docs / repos you embedded.

**GitHub MCP tools**

- Uses a local `github-mcp-server` (Docker) plus your GitHub PAT.
- When **enabled**:
  - The agent can call read-only GitHub tools (issues, repos, releases, etc.).
  - Streaming of agent updates is disabled because tools are async-only.
- When **disabled**:
  - The agent behaves as a pure LLM + RAG assistant with no GitHub access.
- Errors (e.g. Docker, PAT, network) show in the sidebar with an expander for details.

**Matrix HS MCP tools**

- Uses a local MCP server for your Matrix homeserver.
- When **enabled**:
  - The agent can call tools to inspect homeserver health, versions, MSCs, etc.
  - Streaming of agent updates is disabled (same reason as GitHub MCP).
- When **disabled**:
  - The agent cannot see your Matrix homeserver directly; it only has static context.

**LLM model**

- Controls which LLM is used:
  - For normal chat turns.
  - Inside tools (including RAG) unless overridden internally.
- You can switch models at any time; analytics will show cost per model.

**Agent options**

- **Show agent reasoning / tool steps**:
  - When ON and no MCP tools are enabled:
    - Streams LangGraph `updates` for each turn (routing, tool calls, etc.).
  - When MCP tools are enabled:
    - Streaming is disabled; you only see the final state after the run.
  - Errors during streaming are captured and surfaced in the updates panel.

#### 6. Costs

Each assistant response:

- Collects usage metadata from the underlying LLM/tool stack.
- Estimates:
  - **LLM cost** (USD, cents, nano-USD).
  - **Tool cost** (USD, cents, nano-USD) when available.
- Displays a small caption under the answer, e.g.:

> Approximate cost for this answer: LLM 0.012 ¢ + tools 0.003 ¢ (nano-USD: 1234567)

In the analytics page:

- **Global cost**:
  - Total LLM cost and tool cost across all chats.
  - Average cost per answer.
- **Per-chat cost**:
  - Total cost in cents for that chat (LLM and tools).
  - Per-model breakdown: tokens, USD, cents, nano.
- All of this is driven from the metadata stored with each assistant message.

#### 7. Recommended usage flow

1. Configure **Chroma path** and embed at least one collection.
2. Optionally enable **Matrix RAG tool** for grounded Matrix answers.
3. Optionally enable **GitHub MCP** and/or **Matrix HS MCP** if the environment is ready.
4. Pick an **LLM model** that matches your cost/quality trade-off.
5. Chat as usual; watch:
   - The **Agent reasoning** expander for routing and tool calls.
   - The **cost caption** under each assistant message.
6. Use **Chat Analytics** to inspect latency, failures, and cost across sessions.
"""
    )
