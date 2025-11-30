from __future__ import annotations

import streamlit as st


def render_embed_help_panel() -> None:
    st.markdown("### How website embedding works")

    st.markdown(
        """
This page crawls one or more websites, chunks their content, and writes embeddings into a Chroma collection.

Everything you configure here controls **what gets crawled**, **how it is split**, and **how aggressively it writes to Chroma**.

---

#### 1. Base URLs (one per line)

- One URL per line; each URL is a crawl root.
- The crawler will:
  - Start from each base URL.
  - Follow links up to **Max crawl depth**.
  - Respect **Max docs** if set.
- Typical usage:
  - `https://spec.matrix.org/latest/`
  - `https://your-docs.example.com/`

If you only want a subset, point at a deeper path (e.g. `/client-server-api/`) and/or use **Max crawl depth** to keep it tight.

---

#### 2. Chroma DB path

- Filesystem path where your Chroma server stores its collections.
- Must match the Chroma instance used by the chat page.
- Example: `matrix_rag/chroma_db`

If this is wrong, you’ll end up writing into a different Chroma store than the one your chat page is pointing at.

---

#### 3. Chroma collection name

- Name of the collection that will hold the embedded chunks for this crawl.
- If it doesn’t exist, it will be created.
- If it does exist, the behaviour depends on your implementation:
  - Common patterns:
    - **Overwrite**: clear then write.
    - **Append**: add new chunks (risk of duplicates).
- Recommended pattern:
  - Encode source + settings, e.g. `matrix_spec_latest_1200_small_v1`.

Pick a stable naming scheme; it makes analytics and model comparisons less miserable.

---

#### 4. Embedding model

- The OpenAI (or other) model used for embedding each chunk.
- Example: `text-embedding-3-small`.
- Directly drives:
  - Quality of retrieval.
  - Cost per chunk (which you see later in the chat analytics / logs).

If you are cost-sensitive, use the cheaper model here and keep the big LLM for answering.

---

#### 5. Chunking parameters

**Chunk size**

- Target token/character size for each chunk.
- Larger:
  - Fewer chunks, cheaper.
  - More “stuffed” chunks; retrieval can be fuzzier.
- Smaller:
  - More precise retrieval.
  - More chunks, higher embedding cost.

**Chunk overlap**

- How many tokens/characters to overlap between consecutive chunks.
- Avoids cutting important sentences across boundaries.
- Too high → duplicate content and unnecessary cost.
- Too low → risk of losing context on chunk borders.

Rule of thumb:
- Overlap ~10–20% of chunk size is a reasonable starting point.

---

#### 6. Crawl limits

**Max crawl depth**

- Limits how far from the base URL the crawler can go in terms of link hops.
- `1` → only the base page and its direct links.
- Larger values go deeper into the site.
- Keep it sane unless you’re intentionally vacuuming an entire doc set.

**Max docs (0 = unlimited)**

- Hard cap on number of documents/pages to fetch.
- `0` means “no explicit limit; depth controls the scope”.
- Use this when you want a safety valve against massive sites.

**Max chunks (0 = unlimited)**

- Hard cap on number of chunks produced after chunking.
- Good for cost control:
  - If you hit this, the rest of the pages are usually skipped.

---

#### 7. Embedding batch size (chunks per API call)

- Number of chunks bundled into a single embedding API request.
- Higher:
  - Better throughput.
  - Fewer HTTP calls.
  - But individual calls become bigger (risk of hitting size/time limits).
- Lower:
  - Safer for oversized content.
  - Slightly more overhead.

If you see timeouts or API size errors, reduce this value.

---

#### 8. Dry run vs. actual embedding

**Dry run (preflight only)**

- Runs the crawl + chunking **without** writing to Chroma.
- Useful for:
  - Checking:
    - How many URLs will be visited.
    - How many docs/chunks are produced.
    - Rough token/price estimates (if your code reports this).
  - Catching misconfigured base URLs or depth limits before burning money.

Use this first when changing any of:
- Base URLs
- Chunk size / overlap
- Crawl depth / limits

**Run embedding (writes to Chroma)**

- Executes the full pipeline:
  1. Crawl.
  2. Chunk.
  3. Embed.
  4. Write to the specified Chroma collection.
- Progress indicators typically show:
  - Docs/chunks processed.
  - Batches sent.
  - Any errors from the embedding API or Chroma.

Do not run this casually on huge sites without a preflight; it can get expensive fast.

---

#### 9. Recommended workflow

1. Choose **Base URLs** and reasonable **Max crawl depth**.
2. Set **chunk size** and **overlap** (e.g. 1200 / 200 for dense specs).
3. Set **Max docs** and **Max chunks** as guardrails.
4. Double-check **Chroma DB path** and **collection name**.
5. Pick **embedding model** and **batch size**.
6. Click **Dry run**:
   - Inspect pages / docs / chunks counts.
   - Check estimated tokens / price if available.
7. If it looks sane, click **Run embedding**:
   - Wait for completion.
   - Then select the new collection in the chat page sidebar and test retrieval.

Keeping collections versioned (e.g. `_1200_v1`, `_800_v2`) lets you compare chunking strategies and embedding models without blowing away older runs.
"""
    )
