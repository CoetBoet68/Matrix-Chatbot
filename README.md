# Matrix Chatbot

A Streamlit-based Matrix / GitHub assistant with RAG over Chroma, cost-aware analytics, and MCP-based tools.

User guides for the Chat and Embedding workflows are available inside the application UI via the “Help / Guide” buttons.

---

## Prerequisites

You need the following installed locally:

- Python 3.11+ (3.12 recommended)
- `pip` and `venv`
- Docker (for GitHub MCP server and Matrix HS MCP tools)
- Git (to clone this repository)
- Network access to:
  - OpenAI API
  - GitHub API (if using GitHub tools)
  - Your Matrix homeserver (if using Matrix HS MCP tools)

---

## Quick start

### 1. Clone the repository

```bash
git clone <your-repo-url> matrix-chatbot
cd matrix-chatbot
````

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# or on Windows:
# .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment secrets

You have two options:

#### Option A: Use the in-app Secrets page (recommended)

1. Start the app (see step 5 below).
2. From the home screen, click **“Secrets (API Keys & Tokens)”**.
3. Fill in:

   * `OPENAI_API_KEY` (password field)
   * `GITHUB_TOOLSETS` (e.g. `repos,pull_requests,issues`)
   * `GITHUB_PERSONAL_ACCESS_TOKEN` (password field)
4. Click **“Save to environment”**.

   * This updates the running process environment and writes/updates a `.env` file at the project root.

#### Option B: Edit `.env` directly

Create a `.env` file in the project root:

```bash
cat > .env << 'EOF'
OPENAI_API_KEY=sk-...
GITHUB_TOOLSETS=repos,pull_requests,issues
GITHUB_PERSONAL_ACCESS_TOKEN=github_pat_...
EOF
```

The application reads from:

* `os.environ` (real environment)
* Then falls back to `.env` for any missing values

---

### 5. Run the app

From the project root:

```bash
streamlit run app/main.py
```

Then open the URL shown in your terminal (usually `http://localhost:8501`).

---

## Required tokens and why they are needed

### `OPENAI_API_KEY`

Used by:

* The core LLM agent for chat responses
* The RAG embedding pipeline (`text-embedding-*` models)
* Any other OpenAI-based tools / components

Without this key:

* The Chat page cannot generate answers.
* The Embedding page cannot run preflight or embedding.

### `GITHUB_PERSONAL_ACCESS_TOKEN`

Used by:

* The GitHub MCP server (running in Docker) to access GitHub read-only APIs.

Minimum scopes:

* At least `repo` and `read:org` for most real-world setups; your exact scope requirements depend on which repos and operations you need for read-only access.

Functionally:

* Allows the agent’s **GitHub MCP tools** to:

  * Inspect repositories
  * Read issues and pull requests
  * Read releases and metadata
* All access is read-only at the MCP layer as far as this app is concerned.

### `GITHUB_TOOLSETS`

Example:

```text
GITHUB_TOOLSETS=repos,pull_requests,issues
```

Used by:

* The GitHub MCP server to decide which toolsets to expose.

Effect:

* Limits which GitHub tools the agent sees and can call.
* A smaller set limits surface area and load.

---

## Application pages

The Streamlit app is routed by `app/main.py`. Pages:

### Home

Landing page with navigation buttons:

* **Chat with Matrix bot**
* **Embed websites into Chroma**
* **View RAG stats & visualizations**
* **Chat analytics & performance**
* **Secrets (API Keys & Tokens)**

### Secrets page (`render_secrets_page`)

* Reads values from:

  * Environment variables
  * `.env` file
* Lets you edit:

  * `OPENAI_API_KEY`
  * `GITHUB_TOOLSETS`
  * `GITHUB_PERSONAL_ACCESS_TOKEN`
* “Save to environment”:

  * Updates `os.environ` for the running process.
  * Persists the combined mapping back to `.env` (overwrites, comments lost).

### Chat page (`render_chat_page`)

* Multi-chat UI with:

  * SQLite-backed history (`data/chat_history.db`)
  * Per-chat titles, rename, delete
  * Export to JSON/CSV/PDF
* Settings sidebar:

  * Chroma path and RAG collection selection
  * Toggle Matrix RAG tool
  * Toggle GitHub MCP tools
  * Toggle Matrix HS MCP tools
  * LLM model selection
  * Agent streaming options
* Agent:

  * Language model + tools orchestrated via LangChain / LangGraph.
  * Last N messages (window) used for context.
* Cost display:

  * Each assistant message shows a caption with approximate LLM and tool cost
    in cents and nano-USD.
* “Help / Guide” button:

  * In-UI documentation for all chat settings and how the agent works.

### Embed websites into Chroma (`render_embedding_page`)

* Takes base URLs, chunking parameters, and Chroma collection settings.
* Two modes:

  * **Dry run (preflight only)**:

    * Crawls + chunks without writing to Chroma.
    * Shows document count, chunk counts, token estimates, and cost estimate.
  * **Run embedding (writes to Chroma)**:

    * Full pipeline: crawl → chunk → embed → write to Chroma.
    * Shows progress and final vector store stats.
* “Help / Guide” button:

  * In-UI documentation for crawl, chunking, limits, and cost.

### RAG Stats & visualizations (`render_rag_stats_page`)

* Uses `rag.rag_stats.RagStats` to inspect and visualise Chroma collections.
* Helpful for:

  * Verifying collection sizes and metadata
  * Comparing different embedding runs

### Chat analytics & performance (`render_chat_analytics_page`)

* Pulls message metrics from `ChatStorage` / SQLite.
* Global performance:

  * Average latency
  * p95 latency
  * Error rate
  * Latency timeline
* Per-chat breakdown:

  * Latency over time (assistant-only)
  * Tools usage table
  * Raw message metrics with:

    * Latency
    * Tools used
    * Error flag
    * RAG / GitHub / Matrix MCP flags
    * LLM model
    * Collection name
    * Cost-related fields (LLM and tools, USD / cents / nano)
* Used to understand:

  * Cost hotspots
  * Tool usage patterns
  * Reliability and performance across chats

---

## Agent tools and how they work

The agent is constructed in `model/chat_agent.py` via `build_agent`. It uses LangChain / LangGraph tooling and integrates several tool groups.

### 1. Core LLM

* OpenAI model selected in the Chat sidebar.
* Used for:

  * All conversational responses.
  * Orchestrating tool calls (deciding when to call RAG, GitHub, Matrix, etc.).
* Token and cost usage is captured through `usage_metadata` / `usage` on messages.

### 2. Matrix RAG tool

Enabled by:

* Set a valid Chroma path.
* Select a collection.
* Check “Enable Matrix RAG tool” in the sidebar.

What it does:

* Queries a Chroma collection created by the embedding pipeline.
* Retrieves relevant chunks based on user queries (e.g. Matrix spec, docs).
* The agent then fuses these retrieved chunks into answers.

Use cases:

* Deep Q&A on Matrix specification materials.
* Questions about your own docs if you have embedded them.

Notes:

* You can embed multiple collections (e.g. different chunk sizes/models).
* The selected collection is injected into the system prompt for transparency.

### 3. GitHub MCP tools

Enabled by:

* Providing `GITHUB_PERSONAL_ACCESS_TOKEN` and `GITHUB_TOOLSETS`.
* Starting the GitHub MCP server in Docker.
* Checking “Enable GitHub MCP read-only tools” in the Chat sidebar.

What they do (examples, depending on toolsets):

* `repos`: read repo metadata, trees, files.
* `issues`: list/search GitHub issues.
* `pull_requests`: inspect PRs, their diffs and metadata.

How they are used:

* The agent decides when to call them based on the query:

  * “Show me open bugs in repo X.”
  * “What changed in the last release?”
* Tool calls are logged and visible in:

  * Agent reasoning expander (when streaming is enabled and MCP off).
  * Chat analytics (tool usage counts).

Notes:

* When GitHub MCP is enabled:

  * Streaming updates are disabled (tools are async-only).
  * You still see final state and tool names used.

### 4. Matrix HS MCP tools

Enabled by:

* Having a local Matrix MCP server for your homeserver.
* Checking “Enable Matrix HS MCP tools” in the sidebar.

What they do:

* Check homeserver health, versions, and MSC capabilities via public Matrix endpoints.
* Useful for operational questions like:

  * “Is the homeserver healthy?”
  * “Which MSCs does this homeserver advertise?”

Integration:

* The agent can call these tools when user queries relate to infrastructure / health.

---

## Underlying technologies

* **Streamlit**

  * Front-end UI and routing (`app/main.py` + page modules).
* **LangChain / LangGraph**

  * Agent orchestration and tool calling.
* **OpenAI API**

  * Chat models (LLM) and embedding models.
* **Chroma**

  * Vector store for RAG collections.
  * Default path: `matrix_rag/chroma_db` (configurable in UI).
* **SQLite**

  * Chat history and analytics data via `ChatStorage`.
  * Default file: `data/chat_history.db`.
* **GitHub MCP server**

  * Runs in Docker, exposes GitHub as a set of MCP tools.
* **Matrix HS MCP server**

  * Local MCP server for Matrix homeserver tools.
* **ReportLab (optional)**

  * PDF export for chat history.

---

## Models supported

### LLM models

Configured via `rag.config.settings.llm_choices` and `llm_default`.

Out of the box, cost logic specifically recognises:

* `gpt-4.1-nano`
* `gpt-4.1-mini`
* `gpt-4.1`

Anything else you add to `llm_choices` will still work, but cost estimation will fall back to `DEFAULT_LLM_PRICING`.

To add explicit cost curves:

* Update the `LLM_PRICING` mapping in `app/chat.py`.

### Embedding models

Driven by the embedding page text input and default:

* `text-embedding-3-small` (default, cheap)
* `text-embedding-3-large`
* `text-embedding-ada-002` (legacy)

Prices for these are defined in `EMBED_MODEL_PRICES_USD_PER_1M` in `app/embedding.py`.
Update this mapping if you:

* Add new embedding models.
* Need to adjust prices based on current OpenAI pricing.

---

## Data storage locations and cleanup

### Chat history (SQLite)

* Location: `data/chat_history.db`
* Created automatically when you first use the Chat page.
* Contents:

  * All chats, messages, metadata (latency, tools, cost, flags).

To delete all chat history:

```bash
rm -f data/chat_history.db
```

The app will recreate an empty DB when needed.

### Chroma DB

* Default path: `matrix_rag/chroma_db`
  (Set in the Chat sidebar “Chroma persist directory” and in the Embedding page.)
* Contents:

  * Collections of document chunks and embeddings.

To wipe all Chroma data:

```bash
rm -rf matrix_rag/chroma_db
```

To delete a specific collection:

* Use your own Chroma admin scripts or the RAG stats page if you hook in deletion.
* Or manually use a small script via `chromadb.HttpClient` to drop a named collection.

---

## Adjusting the base system prompt

The core system prompt lives in:

* `model/prompt.py` → `BASE_SYSTEM_PROMPT`

This text:

* Defines the assistant persona.
* Specifies how tools should be used.
* Describes expected output style and constraints.

### How to adjust for your use case

1. Open `model/prompt.py` and locate `BASE_SYSTEM_PROMPT`.

2. Modify or extend it with:

   * Domain-specific guidance (Matrix, your internal stack, compliance, etc.).
   * Style rules (short vs long answers, code-heavy, etc.).
   * Tool usage preferences:

     * When to call RAG vs answer directly.
     * When to inspect GitHub vs RAG vs Matrix HS tools.

3. Optionally, maintain multiple variants:

   * `BASE_SYSTEM_PROMPT_DEVOPS`
   * `BASE_SYSTEM_PROMPT_SUPPORT`
   * etc.
     Then choose which one to use when building the agent.

4. After any change, restart the Streamlit app to ensure the updated prompt is loaded.

Guidelines:

* Keep a section that enumerates all tools and how/when to use them.
* Be explicit about not hallucinating data when tools exist.
* For cost-sensitive use cases, instruct the model to:

  * Prefer RAG over broad MCP exploration.
  * Avoid unnecessary tool calls.

---

## Additional notes and tips

* If the GitHub MCP tools show an error in the Chat sidebar:

  * Check Docker is running.
  * Verify the MCP server image and configuration.
  * Check that `GITHUB_PERSONAL_ACCESS_TOKEN` and `GITHUB_TOOLSETS` are set.
* If Matrix HS MCP tools fail:

  * Confirm the local MCP server is reachable.
  * Verify the homeserver base URL and network access.
* If PDF export fails:

  * Install `reportlab`:

    ```bash
    pip install reportlab
    ```
* For performance:

  * Use `gpt-4.1-mini` for cheaper, faster responses.
  * Use fewer tools unless the question requires them.
* For safety and isolation:

  * Run this project in a dedicated virtualenv and a dedicated Chroma directory.

This should give you enough detail to bring the system up from scratch, manage secrets and storage, and safely evolve the agent, tools, and prompts for your own use cases.
