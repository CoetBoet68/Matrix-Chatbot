from __future__ import annotations

from typing import Callable, List, Optional

import streamlit as st

from rag.rag_embedding import EmbeddingConfig, RagEmbedder
from .embed_help import render_embed_help_panel
from .prices import EMBED_MODEL_PRICES_USD_PER_1M


def _parse_urls(multiline: str) -> List[str]:
    return [u.strip() for u in multiline.splitlines() if u.strip()]


def render_embedding_page(on_back: Optional[Callable[[], None]] = None) -> None:
    col_title, col_help = st.columns([4, 1])
    with col_title:
        st.title("Embed websites into Chroma")
    with col_help:
        if st.button("Help / Guide"):
            st.session_state["show_embed_help"] = not st.session_state.get(
                "show_embed_help", False
            )

    if st.session_state.get("show_embed_help"):
        render_embed_help_panel()
        st.markdown("---")

    if on_back is not None:
        if st.button("← Back to main menu"):
            on_back()
            return

    st.markdown("### Configuration")

    with st.form("embed_config"):
        default_urls = "https://spec.matrix.org/latest/"
        urls_input = st.text_area(
            "Base URLs (one per line)",
            value=default_urls,
            help="Each line is a base URL to crawl with RecursiveUrlLoader.",
            height=100,
        )

        col1, col2 = st.columns(2)
        with col1:
            chroma_db_path = st.text_input(
                "Chroma DB path",
                value="matrix_rag/chroma_db",
            )
            chroma_collection = st.text_input(
                "Chroma collection name",
                value="matrix_spec_latest_1200_small_V1",
            )
            embedding_model = st.text_input(
                "Embedding model",
                value="text-embedding-3-small",
            )
        with col2:
            chunk_size = st.number_input("Chunk size", value=1200, min_value=100)
            chunk_overlap = st.number_input(
                "Chunk overlap", value=200, min_value=0, max_value=5000
            )
            max_crawl_depth = st.number_input(
                "Max crawl depth", value=1000, min_value=1
            )

        col3, col4 = st.columns(2)
        with col3:
            max_docs = st.number_input(
                "Max docs (0 = unlimited)", value=0, min_value=0, step=1
            )
        with col4:
            max_chunks = st.number_input(
                "Max chunks (0 = unlimited)", value=20000, min_value=0, step=500
            )

        batch_size = st.number_input(
            "Embedding batch size (chunks per API call)",
            value=500,
            min_value=50,
            max_value=5000,
            step=50,
            help="Controls how many chunks are sent per batch to the embedding API.",
        )

        do_preflight = st.form_submit_button("Dry run (preflight only)")
        do_embed = st.form_submit_button("Run embedding (writes to Chroma)")

    urls = _parse_urls(urls_input)
    if not urls:
        st.error("Please provide at least one base URL.")
        return

    cfg = EmbeddingConfig(
        source_urls=urls,
        chroma_db_path=chroma_db_path,
        chroma_collection=chroma_collection,
        embedding_model=embedding_model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        max_crawl_depth=max_crawl_depth,
        max_docs=max_docs or None,
        max_chunks=max_chunks or None,
        batch_size=batch_size,
    )

    embedder = RagEmbedder(cfg)

    if do_preflight:
        st.markdown("### Preflight (Dry Run)")

        status_main = st.empty()
        status_docs = st.empty()
        status_chunks = st.empty()

        def doc_progress(count: int, url: str) -> None:
            status_main.write("Loading documents from source URLs ...")
            status_docs.write(
                f"Documents loaded so far: **{count}** (latest from `{url}`)"
            )

        def chunk_progress(count: int) -> None:
            status_main.write("Preparing chunks ...")
            status_chunks.write(f"Chunks created so far: **{count}**")

        try:
            with st.spinner("Running preflight analysis ..."):
                stats = embedder.preflight(
                    doc_progress_cb=doc_progress,
                    chunk_progress_cb=chunk_progress,
                )
        except Exception as e:
            st.error(f"Preflight failed: {e}")
            return

        status_main.write("Preflight complete.")
        status_docs.write(f"Total documents loaded: **{stats['docs_loaded']}**")
        status_chunks.write(f"Total chunks created: **{stats['total_chunks']}**")

        docs_loaded = stats["docs_loaded"]
        total_chunks = stats["total_chunks"]
        planned_chunks = stats["planned_chunks"]
        total_tokens = stats["total_tokens"]
        avg_tokens = stats["avg_tokens_per_chunk"]
        unique_sources = stats["unique_sources"]

        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Documents crawled", docs_loaded)
        col_b.metric("Total chunks", total_chunks)
        col_c.metric("Planned chunks", planned_chunks)

        col_d, col_e, col_f = st.columns(3)
        col_d.metric("Total tokens (est.)", f"{total_tokens:,}")
        col_e.metric("Avg tokens / chunk", f"{avg_tokens:.1f}")
        col_f.metric("Unique sources", unique_sources)

        price_per_1m = EMBED_MODEL_PRICES_USD_PER_1M.get(embedding_model)
        if price_per_1m is not None:
            est_cost = total_tokens / 1_000_000.0 * price_per_1m
            st.metric(
                "Estimated embedding cost (full run)",
                f"${est_cost:.4f}",
                help=(
                    f"Assumes {embedding_model} at "
                    f"${price_per_1m:.4f} per 1M tokens."
                ),
            )
        else:
            st.info(
                "No price configured for this embedding model. "
                "Add it to EMBED_MODEL_PRICES_USD_PER_1M to see cost estimates."
            )

        st.write("Embedding configuration:")
        st.json(
            {
                "embedding_model": embedding_model,
                "chroma_db_path": chroma_db_path,
                "chroma_collection": chroma_collection,
                "max_chunks": cfg.max_chunks,
                "batch_size": batch_size,
            }
        )

        st.info(
            "Dry run completed. Use these numbers as an upper bound on token cost. "
            "If you're happy, rerun with 'Run embedding'."
        )

    if do_embed:
        st.markdown("### Embedding run")

        status_main = st.empty()
        status_docs = st.empty()
        status_chunks = st.empty()
        progress_bar = st.progress(0.0)
        progress_text = st.empty()

        def doc_progress(count: int, url: str) -> None:
            status_main.write("Loading documents from source URLs ...")
            status_docs.write(
                f"Documents loaded so far: **{count}** (latest from `{url}`)"
            )

        def chunk_progress(count: int) -> None:
            status_main.write("Preparing chunks ...")
            status_chunks.write(f"Chunks created so far: **{count}**")

        def embed_progress(done: int, total: int) -> None:
            status_main.write("Embedding chunks into Chroma ...")
            frac = done / total if total else 0.0
            progress_bar.progress(frac)
            progress_text.text(f"Embedded {done}/{total} chunks ...")

        try:
            with st.spinner("Running full embedding pipeline ..."):
                result = embedder.run_embedding(
                    doc_progress_cb=doc_progress,
                    chunk_progress_cb=chunk_progress,
                    embed_progress_cb=embed_progress,
                )

            status_main.write("Embedding pipeline completed.")
            progress_bar.progress(1.0)
            progress_text.text("Embedding completed.")
        except Exception as e:
            st.error(f"Embedding failed: {e}")
            return

        col1, col2 = st.columns(2)
        col1.metric("Documents loaded", result["docs_loaded"])
        col2.metric("Chunks embedded", result["chunks_embedded"])

        st.write("Vector store info:")
        st.json(
            {
                "vectors_in_store": result["vectors_in_store"],
                "chroma_db_path": result["chroma_db_path"],
                "chroma_collection": result["chroma_collection"],
                "batch_size": batch_size,
            }
        )

        st.success("Embedding completed and persisted to Chroma.")
