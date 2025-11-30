from __future__ import annotations

from typing import Callable, Optional

import streamlit as st
import pandas as pd

from rag.rag_stats import RagStats
from prices import EMBED_MODEL_PRICES_USD_PER_1M

try:
    import numpy as np
except Exception:
    np = None

try:
    from sklearn.decomposition import PCA
except Exception:
    PCA = None


def _format_int(n: int | float) -> str:
    try:
        return f"{int(n):,}"
    except Exception:
        return str(n)


def render_rag_stats_page(on_back: Optional[Callable[[], None]] = None) -> None:
    st.title("RAG Stats & Visualizations")

    if on_back is not None:
        if st.button("← Back to main menu"):
            on_back()
            return

    st.markdown("### Chroma directory")

    persist_dir = st.text_input(
        "Chroma persist directory",
        value="matrix_rag/chroma_db",
        help="Path where Chroma collections are stored.",
    )

    if not persist_dir:
        st.error("Please provide a Chroma persist directory.")
        return

    try:
        stats = RagStats(persist_dir)
        collections = stats.list_collections()
    except Exception as e:
        st.error(f"Failed to load collections from '{persist_dir}': {e}")
        return

    if not collections:
        st.warning("No collections found in this Chroma directory.")
        return

    collection_name = st.selectbox(
        "Select collection",
        options=collections,
        index=0,
    )

    with st.expander("Danger zone: delete collection", expanded=False):
        st.warning(
            "Deleting a collection is irreversible. This will remove all vectors "
            "and metadata associated with this collection from the Chroma database."
        )
        confirm = st.checkbox("I understand, enable delete button")
        delete_clicked = st.button("Delete this collection", type="primary", disabled=not confirm)

        if delete_clicked and confirm:
            try:
                stats.client.delete_collection(name=collection_name)
                st.success(f"Collection '{collection_name}' deleted.")
                st.rerun()
            except Exception as e:
                st.error(f"Failed to delete collection: {e}")

    st.markdown("### PCA configuration")

    pca_limit = st.number_input(
        "PCA sample size (vectors)",
        value=1000,
        min_value=200,
        max_value=5000,
        step=100,
        help="How many vectors to pull for PCA visualization. Smaller = faster.",
    )

    st.markdown("### Embedding model (for cost estimate)")

    embedding_model = st.selectbox(
        "Embedding model used for this collection",
        options=list(EMBED_MODEL_PRICES_USD_PER_1M.keys()),
        index=0,
        help="Used only to estimate embedding cost from token counts.",
    )

    if st.button("Load stats & visualize"):
        try:
            col_stats = stats.compute_stats_full(collection_name)
        except Exception as e:
            st.error(f"Failed to compute stats: {e}")
            return

        st.markdown("### Collection stats (full)")

        row1_col1, row1_col2, row1_col3, row1_col4 = st.columns(4)
        row1_col1.metric("Collection", col_stats.name)
        row1_col2.metric(
            "Vectors (total)",
            _format_int(col_stats.total_vectors),
        )
        row1_col3.metric(
            "Documents (total)",
            _format_int(col_stats.total_documents),
        )
        row1_col4.metric(
            "Embedding dim",
            col_stats.dim or 0,
        )

        row2_col1, row2_col2, row2_col3 = st.columns(3)
        row2_col1.metric(
            "Avg doc length (chars)",
            f"{col_stats.avg_doc_length_chars:.1f}",
        )
        row2_col2.metric(
            "Unique sources",
            col_stats.unique_sources,
        )
        row2_col3.metric(
            "Avg tokens / doc",
            f"{col_stats.avg_tokens_per_doc:.1f}",
        )

        st.markdown("#### Source distribution")
        src_items = sorted(
            col_stats.source_counts.items(), key=lambda kv: kv[1], reverse=True
        )
        if src_items:
            top_n = min(30, len(src_items))
            top_items = src_items[:top_n]
            df_sources = pd.DataFrame(top_items, columns=["source", "count"])
            st.bar_chart(df_sources, x="source", y="count")
        else:
            st.info("No source metadata found in collection.")

        st.markdown("### Token and cost estimates (full collection)")

        price_per_1m = EMBED_MODEL_PRICES_USD_PER_1M.get(embedding_model)

        if col_stats.total_tokens <= 0:
            st.info(
                "Token statistics are unavailable (tiktoken not installed or no documents)."
            )
        else:
            col_tok1, col_tok2 = st.columns(2)
            col_tok1.metric(
                "Total tokens",
                _format_int(col_stats.total_tokens),
            )
            col_tok2.metric(
                "Avg tokens / doc",
                f"{col_stats.avg_tokens_per_doc:.1f}",
            )

            if price_per_1m is not None:
                est_total_cost = (
                    col_stats.total_tokens / 1_000_000.0 * price_per_1m
                )

                st.write(
                    f"Using **{embedding_model}** with price "
                    f"≈ **${price_per_1m:.4f} per 1M tokens**."
                )

                st.metric(
                    "Estimated total embedding cost",
                    f"${est_total_cost:.4f}",
                )
            else:
                st.info(
                    "No price configured for this embedding model. "
                    "Add it to EMBED_MODEL_PRICES_USD_PER_1M to see cost estimates."
                )

        if np is None or PCA is None:
            st.info(
                "NumPy and/or scikit-learn not installed. "
                "Install them to enable PCA projection plots."
            )
            return

        st.markdown("### Embedding PCA projection (2D, sampled)")

        try:
            emb_arr = stats.embeddings_for_pca(collection_name, limit=pca_limit)
        except Exception as e:
            st.error(f"Failed to load embeddings for PCA: {e}")
            return

        if emb_arr is None or emb_arr.shape[0] == 0:
            st.warning("No embeddings available for PCA.")
            return

        n = emb_arr.shape[0]
        st.write(f"Using {n} vectors for PCA.")

        pca = PCA(n_components=2)
        proj = pca.fit_transform(emb_arr)

        st.scatter_chart(
            {
                "pc1": proj[:, 0],
                "pc2": proj[:, 1],
            }
        )
