from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.embedding import render_embedding_page
from app.rag_stats_page import render_rag_stats_page
from app.chat import render_chat_page
from app.chat_analytics_page import render_chat_analytics_page
from app.secrets_page import render_secrets_page


def set_page(page: str) -> None:
    st.session_state["page"] = page


def main():
    st.set_page_config(page_title="Matrix Chatbot", layout="wide")

    page = st.session_state.get("page", "home")

    if page == "home":
        st.markdown(
            """
            <div style="text-align: center; margin-top: 60px;">
              <h1>Matrix Chatbot</h1>
              <p style="font-size: 1.1rem; color: #555;">
                Choose what you want to do:
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        _, col_mid, _ = st.columns([1, 1, 1])
        with col_mid:
            if st.button("Chat with Matrix bot", use_container_width=True):
                set_page("chat")
                st.rerun()

            if st.button("Embed websites into Chroma", use_container_width=True):
                set_page("embedding")
                st.rerun()

            if st.button("View RAG stats & visualizations", use_container_width=True):
                set_page("stats")
                st.rerun()

            if st.button("Chat analytics & performance", use_container_width=True):
                set_page("analytics")
                st.rerun()

            if st.button("Secrets (API Keys & Tokens)", use_container_width=True):
                set_page("secrets")
                st.rerun()

    elif page == "chat":
        render_chat_page(
            on_back=lambda: (set_page("home"), st.rerun()),
            on_open_analytics=lambda: (set_page("analytics"), st.rerun()),
        )

    elif page == "embedding":
        render_embedding_page(on_back=lambda: (set_page("home"), st.rerun()))

    elif page == "stats":
        render_rag_stats_page(on_back=lambda: (set_page("home"), st.rerun()))

    elif page == "analytics":
        render_chat_analytics_page(on_back=lambda: (set_page("home"), st.rerun()))

    elif page == "secrets":
        render_secrets_page(on_back=lambda: (set_page("home"), st.rerun()))


if __name__ == "__main__":
    main()
