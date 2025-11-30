from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from history.chat_storage import ChatStorage


def _get_chat_storage() -> ChatStorage:
    if "chat_storage" not in st.session_state:
        db_path = Path(__file__).resolve().parent.parent / "data" / "chat_history.db"
        st.session_state["chat_storage"] = ChatStorage(db_path)
    return st.session_state["chat_storage"]


def _build_metrics_df(storage: ChatStorage) -> pd.DataFrame:
    rows = storage.get_message_metrics(chat_id=None)
    flat_rows: List[Dict[str, Any]] = []
    for r in rows:
        meta = r.get("metadata") or {}
        flat_rows.append(
            {
                "chat_id": r["chat_id"],
                "role": r["role"],
                "created_at": r["created_at"],
                "latency_ms": meta.get("latency_ms"),
                "tools_used": meta.get("tools_used") or [],
                "error": meta.get("error"),
                "rag_enabled": meta.get("rag_enabled"),
                "github_enabled": meta.get("github_enabled"),
                "matrix_mcp_enabled": meta.get("matrix_mcp_enabled"),
                "llm_model": meta.get("llm_model"),
                "collection_name": meta.get("collection_name"),
                "cost_usd": meta.get("cost_usd"),
                "cost_cents": meta.get("cost_cents"),
                "cost_nano": meta.get("cost_nano"),
                "tool_cost_usd": meta.get("tool_cost_usd"),
                "tool_cost_cents": meta.get("tool_cost_cents"),
                "tool_cost_nano": meta.get("tool_cost_nano"),
                "usage_by_model": meta.get("usage_by_model") or {},
                "cost_breakdown": meta.get("cost_breakdown") or {},
            }
        )
    if not flat_rows:
        return pd.DataFrame(
            columns=[
                "chat_id",
                "role",
                "created_at",
                "latency_ms",
                "tools_used",
                "error",
                "rag_enabled",
                "github_enabled",
                "matrix_mcp_enabled",
                "llm_model",
                "collection_name",
                "cost_usd",
                "cost_cents",
                "cost_nano",
                "tool_cost_usd",
                "tool_cost_cents",
                "tool_cost_nano",
                "usage_by_model",
                "cost_breakdown",
            ]
        )
    df = pd.DataFrame(flat_rows)
    if "created_at" in df.columns:
        df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    return df


def render_chat_analytics_page(on_back) -> None:
    st.title("Chat Analytics")

    storage = _get_chat_storage()
    df = _build_metrics_df(storage)

    if st.button("◀ Back to home"):
        on_back()
        st.stop()

    if df.empty:
        st.info("No analytics data yet. Use the chatbot first.")
        return

    st.subheader("Global performance")

    df_assistant = df[df["role"] == "assistant"].copy()
    df_assistant = df_assistant[df_assistant["latency_ms"].notnull()]

    if df_assistant.empty:
        st.info("No assistant messages with latency data yet.")
    else:
        avg_latency = df_assistant["latency_ms"].mean()
        p95_latency = df_assistant["latency_ms"].quantile(0.95)
        error_rate = (df_assistant["error"].notnull()).mean() * 100.0

        col1, col2, col3 = st.columns(3)
        col1.metric("Avg latency (ms)", f"{avg_latency:.1f}")
        col2.metric("p95 latency (ms)", f"{p95_latency:.1f}")
        col3.metric("Error rate (%)", f"{error_rate:.1f}")

        st.line_chart(
            df_assistant.sort_values("created_at").set_index("created_at")[
                "latency_ms"
            ],
            height=200,
        )

    st.subheader("Global cost")

    df_assistant_cost = df[df["role"] == "assistant"].copy()
    df_assistant_cost = df_assistant_cost[df_assistant_cost["cost_usd"].notnull()]

    if df_assistant_cost.empty:
        st.caption("No cost data yet (no usage metadata or no pricing available).")
    else:
        total_cost_usd = float(df_assistant_cost["cost_usd"].sum())
        avg_cost_usd = float(df_assistant_cost["cost_usd"].mean())
        total_tool_cost_usd = float(
            df_assistant_cost["tool_cost_usd"].fillna(0.0).sum()
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("Total LLM cost (USD)", f"${total_cost_usd:.4f}")
        c2.metric("Avg cost per answer (¢)", f"{avg_cost_usd * 100:.3f}")
        c3.metric("Total tool cost (USD)", f"${total_tool_cost_usd:.4f}")

    st.subheader("Per-chat breakdown")

    chat_ids = sorted(df["chat_id"].unique().tolist())
    selected_chat: Optional[int] = st.selectbox(
        "Select chat", chat_ids, format_func=lambda cid: f"Chat {cid}"
    )

    df_chat = df[df["chat_id"] == selected_chat].copy()

    if df_chat.empty:
        st.info("No metrics for selected chat.")
        return

    st.markdown("**Cost breakdown for this chat**")

    df_chat_assistant = df_chat[
        (df_chat["role"] == "assistant") & df_chat["cost_usd"].notnull()
    ].copy()

    if df_chat_assistant.empty:
        st.caption("No cost data for this chat.")
    else:
        chat_total_cost_usd = float(df_chat_assistant["cost_usd"].sum())
        chat_total_tool_cost_usd = float(
            df_chat_assistant["tool_cost_usd"].fillna(0.0).sum()
        )

        c1, c2 = st.columns(2)
        c1.metric("Chat LLM cost (¢)", f"{chat_total_cost_usd * 100:.3f}")
        c2.metric("Chat tool cost (¢)", f"{chat_total_tool_cost_usd * 100:.3f}")

        agg_models: Dict[str, Dict[str, float]] = {}

        for _, row in df_chat_assistant.iterrows():
            cb = row.get("cost_breakdown") or {}
            if not isinstance(cb, dict):
                continue
            for model, info in cb.items():
                entry = agg_models.setdefault(
                    model,
                    {
                        "usd": 0.0,
                        "nano": 0,
                        "tool_usd": 0.0,
                        "tool_nano": 0,
                        "input_tokens": 0,
                        "output_tokens": 0,
                    },
                )
                entry["usd"] += float(info.get("cost_usd") or 0.0)
                entry["nano"] += int(info.get("cost_nano") or 0)
                entry["tool_usd"] += float(info.get("tool_cost_usd") or 0.0)
                entry["tool_nano"] += int(info.get("tool_cost_nano") or 0)
                entry["input_tokens"] += int(info.get("input_tokens") or 0)
                entry["output_tokens"] += int(info.get("output_tokens") or 0)

        if agg_models:
            rows_cost = []
            for model, info in agg_models.items():
                rows_cost.append(
                    {
                        "model": model,
                        "cost_usd": info["usd"],
                        "cost_cents": info["usd"] * 100.0,
                        "cost_nano": info["nano"],
                        "tool_cost_usd": info["tool_usd"],
                        "tool_cost_cents": info["tool_usd"] * 100.0,
                        "tool_cost_nano": info["tool_nano"],
                        "input_tokens": info["input_tokens"],
                        "output_tokens": info["output_tokens"],
                    }
                )
            df_cost = pd.DataFrame(rows_cost).sort_values(
                "cost_usd", ascending=False
            )
            st.table(df_cost)
        else:
            st.caption("No per-model cost breakdown available.")

    all_tools: List[str] = []
    for lst in df_chat["tools_used"]:
        if isinstance(lst, list):
            all_tools.extend(lst)

    tools_series = pd.Series(all_tools)
    tools_counts = tools_series.value_counts().reset_index()
    tools_counts.columns = ["tool", "count"]

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Latency over time (assistant only)**")
        df_chat_assistant_latency = df_chat[
            (df_chat["role"] == "assistant") & df_chat["latency_ms"].notnull()
        ].copy()
        if not df_chat_assistant_latency.empty:
            st.line_chart(
                df_chat_assistant_latency.set_index("created_at")["latency_ms"],
                height=200,
            )
        else:
            st.caption("No assistant latency data for this chat.")

    with col2:
        st.markdown("**Tools usage (count only)**")
        if not tools_counts.empty:
            st.table(tools_counts)
        else:
            st.caption("No tools used in this chat.")

    st.markdown("**Raw message metrics**")
    df_chat_display = df_chat.copy()
    df_chat_display["tools_used"] = df_chat_display["tools_used"].apply(
        lambda x: ", ".join(x) if isinstance(x, list) else ""
    )
    st.dataframe(
        df_chat_display.sort_values("created_at")[
            [
                "created_at",
                "role",
                "latency_ms",
                "cost_cents",
                "tool_cost_cents",
                "tools_used",
                "error",
                "rag_enabled",
                "github_enabled",
                "matrix_mcp_enabled",
                "llm_model",
                "collection_name",
            ]
        ],
        use_container_width=True,
    )
