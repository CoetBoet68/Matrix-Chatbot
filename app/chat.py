from __future__ import annotations

from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import asyncio
import csv
import io
import json
import time
from collections import defaultdict

import streamlit as st
from langchain_core.tools import BaseTool
from langchain_core.messages import SystemMessage

from history.message_history import MessageHistory
from history.chat_storage import ChatStorage
from model.chat_agent import build_agent, lc_messages_from_history
from model.prompt import BASE_SYSTEM_PROMPT
from rag.config import settings as rag_settings
from rag.rag_stats import RagStats
from github_mcp.github_mcp_tools import get_github_readonly_tools_sync
from matrix_server_functions.matrix_server_tools import get_matrix_server_tools_sync
from .chat_help import render_chat_help_panel
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    HAS_REPORTLAB = True
except Exception:
    HAS_REPORTLAB = False

from prices import LLM_PRICING, DEFAULT_LLM_PRICING

def _get_chat_storage() -> ChatStorage:
    if "chat_storage" not in st.session_state:
        db_path = Path(__file__).resolve().parent.parent / "data" / "chat_history.db"
        st.session_state["chat_storage"] = ChatStorage(db_path)
    return st.session_state["chat_storage"]


def _ensure_current_chat(storage: ChatStorage) -> int:
    if "current_chat_id" in st.session_state and st.session_state["current_chat_id"]:
        return st.session_state["current_chat_id"]

    chats = storage.list_chats(limit=1)
    if chats:
        chat_id = chats[0].id
    else:
        chat_id = storage.create_chat("New chat")

    st.session_state["current_chat_id"] = chat_id
    return chat_id


def _load_history_for_current_chat(storage: ChatStorage) -> MessageHistory:
    chat_id = _ensure_current_chat(storage)
    messages = storage.load_history(chat_id)
    history = MessageHistory(messages=messages)
    st.session_state["chat_history"] = history
    return history


def _get_history() -> MessageHistory:
    storage = _get_chat_storage()
    if "current_chat_id" not in st.session_state:
        _ensure_current_chat(storage)

    if "chat_history" not in st.session_state:
        return _load_history_for_current_chat(storage)

    return st.session_state["chat_history"]

def _build_export_bytes(
    storage: ChatStorage, chat_id: int, fmt: str
) -> Tuple[bytes, str, str]:
    rows = storage.export_chat(chat_id)

    if fmt == "json":
        data = json.dumps(rows, indent=2, ensure_ascii=False).encode("utf-8")
        return data, "application/json", f"chat_{chat_id}.json"

    if fmt == "csv":
        buf = io.StringIO()
        writer = csv.DictWriter(
            buf, fieldnames=["created_at", "role", "content", "metadata"]
        )
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "created_at": r["created_at"],
                    "role": r["role"],
                    "content": r["content"],
                    "metadata": json.dumps(r.get("metadata") or {}, ensure_ascii=False),
                }
            )
        data = buf.getvalue().encode("utf-8")
        return data, "text/csv", f"chat_{chat_id}.csv"

    if fmt == "pdf":
        if not HAS_REPORTLAB:
            raise RuntimeError(
                "PDF export requires the 'reportlab' package. "
                "Install it with: pip install reportlab"
            )

        pdf_buf = io.BytesIO()
        c = canvas.Canvas(pdf_buf, pagesize=A4)
        width, height = A4

        text = c.beginText(40, height - 40)
        text.setFont("Helvetica", 10)

        for r in rows:
            text.textLine(f"[{r['created_at']}] {r['role'].upper()}:")
            content = r["content"] or ""
            for line in (content.splitlines() or [""]):
                text.textLine(line)
            meta = r.get("metadata") or {}
            if meta:
                text.textLine(f"(meta: {json.dumps(meta, ensure_ascii=False)})")
            text.textLine("")

            if text.getY() <= 40:
                c.drawText(text)
                c.showPage()
                text = c.beginText(40, height - 40)
                text.setFont("Helvetica", 10)

        c.drawText(text)
        c.showPage()
        c.save()

        pdf_buf.seek(0)
        data = pdf_buf.getvalue()
        return data, "application/pdf", f"chat_{chat_id}.pdf"

    raise ValueError(f"Unsupported export format: {fmt}")

@st.cache_data(show_spinner=False)
def _get_collection_names(persist_dir: str) -> List[str]:
    stats = RagStats(persist_dir)
    try:
        cols = stats.list_collections()
        return sorted(cols) if cols else []
    except Exception:
        return []


@st.cache_data(show_spinner=False)
def _get_llm_choices() -> List[str]:
    return rag_settings.llm_choices or [rag_settings.llm_default]


@st.cache_resource(show_spinner=True)
def _init_github_mcp(revision: int) -> Dict[str, Any]:
    try:
        tools = get_github_readonly_tools_sync()
        return {"ok": True, "tools": tools, "error": None}
    except Exception as e:
        return {"ok": False, "tools": [], "error": repr(e)}


@st.cache_resource(show_spinner=True)
def _init_matrix_mcp(revision: int) -> Dict[str, Any]:
    try:
        tools = get_matrix_server_tools_sync()
        return {"ok": True, "tools": tools, "error": None}
    except Exception as e:
        return {"ok": False, "tools": [], "error": repr(e)}

def _aggregate_usage_from_messages(messages) -> Dict[str, Dict[str, Any]]:
    usage_by_model: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_cost_nano": 0,
            "tool_cost_nano": 0,
        }
    )

    for m in messages:
        usage = getattr(m, "usage_metadata", None) or getattr(m, "usage", None)
        if not isinstance(usage, dict):
            continue

        model_name = (
            usage.get("model_name")
            or usage.get("model")
            or getattr(m, "model", None)
            or rag_settings.llm_default
        )

        entry = usage_by_model[model_name]

        in_tok = int(
            usage.get("input_tokens")
            or usage.get("prompt_tokens")
            or usage.get("input")
            or 0
        )
        out_tok = int(
            usage.get("output_tokens")
            or usage.get("completion_tokens")
            or usage.get("output")
            or 0
        )
        entry["input_tokens"] += in_tok
        entry["output_tokens"] += out_tok

        total_cost_nano = (
            usage.get("total_cost_nano")
            or usage.get("total_cost_nanos")
            or usage.get("cost_nano")
        )
        if total_cost_nano is None:
            total_cost_usd = usage.get("total_cost_usd") or usage.get("total_cost")
            if total_cost_usd is not None:
                try:
                    total_cost_nano = int(float(total_cost_usd) * 1_000_000_000)
                except Exception:
                    total_cost_nano = None
        if total_cost_nano:
            try:
                entry["total_cost_nano"] += int(total_cost_nano)
            except Exception:
                pass

        tool_cost_nano = (
            usage.get("tool_cost_nano")
            or usage.get("tool_total_cost_nano")
            or usage.get("tools_cost_nano")
        )
        if tool_cost_nano is None:
            tool_cost_usd = (
                usage.get("tool_cost_usd")
                or usage.get("tool_total_cost_usd")
                or usage.get("tools_cost_usd")
            )
            if tool_cost_usd is not None:
                try:
                    tool_cost_nano = int(float(tool_cost_usd) * 1_000_000_000)
                except Exception:
                    tool_cost_nano = None
        if tool_cost_nano:
            try:
                entry["tool_cost_nano"] += int(tool_cost_nano)
            except Exception:
                pass

    return dict(usage_by_model)


def _estimate_cost_from_usage(
    usage_by_model: Dict[str, Dict[str, Any]]
) -> Tuple[float, int, float, int, Dict[str, Any]]:
    total_cost_nano = 0
    total_tool_cost_nano = 0

    for _, u in (usage_by_model or {}).items():
        total_cost_nano += int(u.get("total_cost_nano") or 0)
        total_tool_cost_nano += int(u.get("tool_cost_nano") or 0)

    breakdown: Dict[str, Any] = {}

    if total_cost_nano > 0 or total_tool_cost_nano > 0:
        for model, u in (usage_by_model or {}).items():
            model_cost_nano = int(u.get("total_cost_nano") or 0)
            model_tool_cost_nano = int(u.get("tool_cost_nano") or 0)
            breakdown[model] = {
                "input_tokens": int(u.get("input_tokens") or 0),
                "output_tokens": int(u.get("output_tokens") or 0),
                "cost_nano": model_cost_nano,
                "cost_usd": model_cost_nano / 1_000_000_000 if model_cost_nano else 0.0,
                "tool_cost_nano": model_tool_cost_nano,
                "tool_cost_usd": (
                    model_tool_cost_nano / 1_000_000_000 if model_tool_cost_nano else 0.0
                ),
            }
    else:
        for model, u in (usage_by_model or {}).items():
            price_cfg = LLM_PRICING.get(model, DEFAULT_LLM_PRICING)
            in_price = float(price_cfg.get("input_usd_per_1k_tokens", 0.0))
            out_price = float(price_cfg.get("output_usd_per_1k_tokens", 0.0))

            in_tok = int(u.get("input_tokens") or 0)
            out_tok = int(u.get("output_tokens") or 0)

            cost_in = (in_tok / 1000.0) * in_price
            cost_out = (out_tok / 1000.0) * out_price
            cost_usd = cost_in + cost_out
            cost_nano = int(cost_usd * 1_000_000_000)

            total_cost_nano += cost_nano

            breakdown[model] = {
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cost_nano": cost_nano,
                "cost_usd": cost_usd,
                "tool_cost_nano": 0,
                "tool_cost_usd": 0.0,
            }

    total_cost_usd = total_cost_nano / 1_000_000_000 if total_cost_nano else 0.0
    total_tool_cost_usd = (
        total_tool_cost_nano / 1_000_000_000 if total_tool_cost_nano else 0.0
    )

    return total_cost_usd, total_cost_nano, total_tool_cost_usd, total_tool_cost_nano, breakdown

def _render_sidebar(storage: ChatStorage, on_open_analytics) -> dict:
    with st.sidebar:
        st.header("Chats")
        if st.button("◀ Back to home"):
            st.session_state["back_to_home"] = True

        current_chat_id = st.session_state.get("current_chat_id")
        if current_chat_id is None:
            current_chat_id = _ensure_current_chat(storage)

        chats = storage.list_chats()
        chat_ids = [c.id for c in chats]

        if chat_ids:
            id_to_title = {c.id: c.title for c in chats}
            selected = st.radio(
                "Select a chat",
                chat_ids,
                index=chat_ids.index(current_chat_id)
                if current_chat_id in chat_ids
                else 0,
                format_func=lambda cid: id_to_title.get(cid, f"Chat {cid}"),
            )

            if selected != current_chat_id:
                st.session_state["current_chat_id"] = selected
                _load_history_for_current_chat(storage)
                st.rerun()
        else:
            st.caption("No chats yet.")

        if st.button("New chat"):
            new_id = storage.create_chat("New chat")
            st.session_state["current_chat_id"] = new_id
            st.session_state["chat_history"] = MessageHistory()
            st.rerun()

        if chat_ids:
            st.markdown("---")
            current_chat_id = st.session_state["current_chat_id"]
            current_title = next(
                (c.title for c in chats if c.id == current_chat_id),
                "Current chat",
            )
            new_title = st.text_input(
                "Rename current chat",
                value=current_title,
                key=f"rename_chat_{current_chat_id}",
            )
            if st.button("Save title"):
                storage.rename_chat(current_chat_id, new_title or "Untitled chat")
                st.rerun()

            if st.button("Delete current chat"):
                storage.delete_chat(current_chat_id)
                remaining = storage.list_chats(limit=1)
                if remaining:
                    new_id = remaining[0].id
                    st.session_state["current_chat_id"] = new_id
                    _load_history_for_current_chat(storage)
                else:
                    new_id = storage.create_chat("New chat")
                    st.session_state["current_chat_id"] = new_id
                    st.session_state["chat_history"] = MessageHistory()
                st.rerun()

        st.markdown("---")
        st.subheader("Export current chat")

        current_chat_id = st.session_state.get("current_chat_id")
        if current_chat_id:
            export_format = st.selectbox(
                "Format", ["json", "csv", "pdf"], key="export_format"
            )

            if export_format == "pdf" and not HAS_REPORTLAB:
                st.info(
                    "PDF export requires the 'reportlab' package "
                    "(install with: pip install reportlab)."
                )
            else:
                try:
                    data, mime, filename = _build_export_bytes(
                        storage, current_chat_id, export_format
                    )
                    st.download_button(
                        "Download export",
                        data=data,
                        file_name=filename,
                        mime=mime,
                        key=f"download_export_{current_chat_id}_{export_format}",
                    )
                except Exception as e:
                    st.error(f"Failed to build export: {e}")
        else:
            st.caption("No chat selected to export.")

        st.markdown("---")
        st.subheader("Analytics")

        if st.button("Open Chat Analytics"):
            on_open_analytics()
            st.stop()

        st.markdown("---")
        st.header("Chat Settings")

        st.subheader("Chroma")

        chroma_path = st.text_input(
            "Chroma persist directory",
            value="matrix_rag/chroma_db",
            help="Path where Chroma collections are stored.",
        )

        st.subheader("RAG")

        collections: List[str] = []
        if chroma_path:
            collections = _get_collection_names(chroma_path)

        if not chroma_path:
            st.info("Set a Chroma directory to enable RAG.")
            collection_name: str | None = None
            enable_rag = False
        elif not collections:
            st.info("You need to embed a collection first before RAG becomes available.")
            collection_name = None
            enable_rag = False
        else:
            collection_name = st.selectbox(
                "Chroma collection",
                options=collections,
                index=0,
                help="Chroma collection to use for Matrix RAG.",
            )
            enable_rag = st.checkbox("Enable Matrix RAG tool", value=True)

        st.subheader("GitHub MCP tools")

        if "github_mcp_retry" not in st.session_state:
            st.session_state["github_mcp_retry"] = 0
        retry_rev = st.session_state["github_mcp_retry"]

        github_state = _init_github_mcp(retry_rev)

        if not github_state["ok"]:
            st.warning(
                "GitHub MCP tools unavailable (Docker / GitHub server / token issue). "
                "Fix the environment and click retry."
            )
            with st.expander("Show MCP error details"):
                st.code(github_state["error"] or "Unknown error")

            if st.button("Retry MCP init"):
                st.session_state["github_mcp_retry"] += 1
                st.rerun()

            enable_github = False
            github_tools: List[BaseTool] = []
        else:
            st.caption("GitHub MCP tools initialised successfully.")
            enable_github = st.checkbox(
                "Enable GitHub MCP read-only tools",
                value=False,
                help="Uses Docker + github-mcp-server with your PAT.",
            )
            github_tools = github_state["tools"]

        st.subheader("Matrix HS MCP tools")

        if "matrix_mcp_retry" not in st.session_state:
            st.session_state["matrix_mcp_retry"] = 0
        matrix_retry_rev = st.session_state["matrix_mcp_retry"]

        matrix_state = _init_matrix_mcp(matrix_retry_rev)

        if not matrix_state["ok"]:
            st.warning(
                "Matrix HS MCP tools unavailable (local server / dependencies issue). "
                "Fix the environment and click retry."
            )
            with st.expander("Show Matrix MCP error details"):
                st.code(matrix_state["error"] or "Unknown error")

            if st.button("Retry Matrix MCP init"):
                st.session_state["matrix_mcp_retry"] += 1
                st.rerun()

            enable_matrix_mcp = False
            matrix_mcp_tools: List[BaseTool] = []
        else:
            st.caption("Matrix HS MCP tools initialised successfully.")
            enable_matrix_mcp = st.checkbox(
                "Enable Matrix HS MCP tools",
                value=True,
                help=(
                    "Tools for checking homeserver health, versions and MSC capabilities "
                    "via public Matrix endpoints."
                ),
            )
            matrix_mcp_tools = matrix_state["tools"]

        st.subheader("LLM")
        llm_choices = _get_llm_choices()
        default_llm_idx = 0
        if rag_settings.llm_default in llm_choices:
            default_llm_idx = llm_choices.index(rag_settings.llm_default)

        llm_model = st.selectbox(
            "LLM model",
            options=llm_choices,
            index=default_llm_idx,
            help="Model used both by the agent and the RAG tool.",
        )

        st.subheader("Agent options")
        show_agent_updates = st.checkbox(
            "Show agent reasoning / tool steps",
            value=True,
            help=(
                "Streams LangGraph agent updates (model + tools) while it runs. "
                "Streaming is disabled when MCP tools are enabled."
            ),
        )

    return {
        "chroma_path": chroma_path,
        "collection_name": collection_name,
        "enable_rag": enable_rag,
        "enable_github": enable_github,
        "github_tools": github_tools,
        "enable_matrix_mcp": enable_matrix_mcp,
        "matrix_mcp_tools": matrix_mcp_tools,
        "llm_model": llm_model,
        "show_agent_updates": show_agent_updates,
    }


def _render_chat_history(history: MessageHistory) -> None:
    for msg in history.messages:
        if msg.role == "user":
            with st.chat_message("user"):
                st.markdown(msg.content)
        elif msg.role == "assistant":
            with st.chat_message("assistant"):
                st.markdown(msg.content)


def _run_async(coro):
    try:
        return asyncio.run(coro)
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()


def _extract_tools_from_result(result: Any) -> List[str]:
    tools: set[str] = set()

    if not isinstance(result, dict):
        return []

    messages = result.get("messages") or []
    for m in messages:
        tool_calls = getattr(m, "tool_calls", None)
        if tool_calls is None:
            additional_kwargs = getattr(m, "additional_kwargs", {})
            if isinstance(additional_kwargs, dict):
                tool_calls = additional_kwargs.get("tool_calls")

        if isinstance(tool_calls, list):
            for c in tool_calls:
                name = None
                if isinstance(c, dict):
                    name = c.get("name") or c.get("tool")
                else:
                    name = getattr(c, "name", None) or getattr(c, "tool", None)
                if name:
                    tools.add(str(name))

        m_role = getattr(m, "role", None) or getattr(m, "type", None)
        if m_role == "tool":
            name = getattr(m, "name", None) or getattr(m, "tool", None)
            if name:
                tools.add(str(name))

    top_tool_calls = result.get("tool_calls")
    if isinstance(top_tool_calls, list):
        for c in top_tool_calls:
            name = None
            if isinstance(c, dict):
                name = c.get("name") or c.get("tool")
            else:
                name = getattr(c, "name", None) or getattr(c, "tool", None)
            if name:
                tools.add(str(name))

    return sorted(tools)


def _run_agent_and_stream(
    user_input: str,
    history: MessageHistory,
    enable_rag: bool,
    chroma_path: str,
    collection_name: str | None,
    enable_github: bool,
    github_tools: List[BaseTool],
    enable_matrix_mcp: bool,
    matrix_mcp_tools: List[BaseTool],
    llm_model: str,
    show_agent_updates: bool,
) -> Tuple[str, Dict[str, Any]]:
    safe_collection_name = collection_name or ""

    agent = build_agent(
        enable_rag=enable_rag,
        collection_name=safe_collection_name,
        enable_github=enable_github,
        llm_model=llm_model,
        chroma_path=chroma_path,
        github_tools=github_tools,
        enable_matrix_mcp=enable_matrix_mcp,
        matrix_mcp_tools=matrix_mcp_tools,
    )

    window = history.last_n(6)
    lc_messages = lc_messages_from_history(window)

    system_text = BASE_SYSTEM_PROMPT
    system_text += f"\n\nSelected RAG collection: {safe_collection_name or '(none)'}"
    system_text += f"\nSelected LLM model: {llm_model}"
    if chroma_path:
        system_text += f"\nChroma path: {chroma_path}"
    system_text += (
        f"\nGitHub MCP tools: "
        f"{'enabled' if enable_github and github_tools else 'disabled'}"
    )
    system_text += (
        f"\nMatrix HS MCP tools: "
        f"{'enabled' if enable_matrix_mcp and matrix_mcp_tools else 'disabled'}"
    )
    system_msg = SystemMessage(content=system_text)
    full_messages = [system_msg] + lc_messages

    updates_container = st.expander(
        "Agent reasoning / tool calls", expanded=show_agent_updates
    )
    error_str: Optional[str] = None
    result: Dict[str, Any] | None = None

    start = time.perf_counter()
    with updates_container:
        updates_placeholder = st.empty()

        if show_agent_updates:
            if (enable_github and github_tools) or (
                enable_matrix_mcp and matrix_mcp_tools
            ):
                updates_placeholder.write(
                    "Streaming updates are disabled when MCP tools are enabled "
                    "(GitHub or Matrix HS) because they are async-only. "
                    "The final agent state will be shown here after the run."
                )
            else:
                updates_lines: List[str] = []
                try:
                    for chunk in agent.stream(
                        {"messages": full_messages}, stream_mode="updates"
                    ):
                        updates_lines.append(str(chunk))
                        last = updates_lines[-20:]
                        updates_placeholder.code("\n".join(last))
                except Exception as e:
                    error_str = repr(e)
                    updates_placeholder.error(f"Error during streaming: {error_str}")

    try:
        result = _run_async(agent.ainvoke({"messages": full_messages}))
    except Exception as e:
        if error_str is None:
            error_str = repr(e)
        result = {}

    end = time.perf_counter()
    latency_ms = (end - start) * 1000.0

    if show_agent_updates and enable_github and github_tools:
        try:
            from pprint import pformat

            updates_placeholder.code(pformat(result))
        except Exception:
            updates_placeholder.code(str(result))

    messages = (result or {}).get("messages") or []
    if not messages:
        content = "No response from agent."
    else:
        final_msg = messages[-1]
        content = getattr(final_msg, "content", None) or str(final_msg)

    tools_used = _extract_tools_from_result(result or {})

    usage_by_model = _aggregate_usage_from_messages(messages)
    (
        total_cost_usd,
        total_cost_nano,
        total_tool_cost_usd,
        total_tool_cost_nano,
        cost_breakdown,
    ) = _estimate_cost_from_usage(usage_by_model)

    metadata: Dict[str, Any] = {
        "latency_ms": latency_ms,
        "tools_used": tools_used,
        "error": error_str,
        "rag_enabled": enable_rag,
        "github_enabled": enable_github,
        "matrix_mcp_enabled": enable_matrix_mcp,
        "llm_model": llm_model,
        "chroma_path": chroma_path,
        "collection_name": safe_collection_name,
        "usage_by_model": usage_by_model,
        "cost_usd": total_cost_usd if total_cost_usd > 0 else None,
        "cost_cents": total_cost_usd * 100.0 if total_cost_usd > 0 else None,
        "cost_nano": total_cost_nano if total_cost_nano > 0 else None,
        "tool_cost_usd": total_tool_cost_usd if total_tool_cost_usd > 0 else None,
        "tool_cost_cents": total_tool_cost_usd * 100.0
        if total_tool_cost_usd > 0
        else None,
        "tool_cost_nano": total_tool_cost_nano if total_tool_cost_nano > 0 else None,
        "cost_breakdown": cost_breakdown,
    }

    return content, metadata


def render_chat_page(on_back, on_open_analytics) -> None:
    col_title, col_help = st.columns([4, 1])
    with col_title:
        st.title("Chat with Matrix Chatbot")
    with col_help:
        if st.button("Help / Guide"):
            st.session_state["show_chat_help"] = not st.session_state.get(
                "show_chat_help", False
            )

    if st.session_state.get("show_chat_help"):
        render_chat_help_panel()
        st.markdown("---")

    storage = _get_chat_storage()
    sidebar_state = _render_sidebar(storage, on_open_analytics)

    if st.session_state.get("back_to_home"):
        st.session_state["back_to_home"] = False
        on_back()
        st.stop()

    history = _get_history()
    _render_chat_history(history)

    user_input = st.chat_input("Ask anything about Matrix or your GitHub repos...")
    if not user_input:
        return

    current_chat_id = st.session_state["current_chat_id"]

    user_meta: Dict[str, Any] = {
        "latency_ms": 0.0,
        "tools_used": [],
        "error": None,
        "rag_enabled": sidebar_state["enable_rag"],
        "github_enabled": sidebar_state["enable_github"],
        "matrix_mcp_enabled": sidebar_state["enable_matrix_mcp"],
        "llm_model": sidebar_state["llm_model"],
        "chroma_path": sidebar_state["chroma_path"],
        "collection_name": sidebar_state["collection_name"] or "",
        "is_user": True,
        "usage_by_model": {},
        "cost_usd": None,
        "cost_cents": None,
        "cost_nano": None,
        "tool_cost_usd": None,
        "tool_cost_cents": None,
        "tool_cost_nano": None,
        "cost_breakdown": {},
    }

    history.add("user", user_input, metadata=user_meta)
    storage.append_message(current_chat_id, "user", user_input, metadata=user_meta)

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        response, meta = _run_agent_and_stream(
            user_input=user_input,
            history=history,
            enable_rag=sidebar_state["enable_rag"],
            chroma_path=sidebar_state["chroma_path"],
            collection_name=sidebar_state["collection_name"],
            enable_github=sidebar_state["enable_github"],
            github_tools=sidebar_state["github_tools"],
            enable_matrix_mcp=sidebar_state["enable_matrix_mcp"],
            matrix_mcp_tools=sidebar_state["matrix_mcp_tools"],
            llm_model=sidebar_state["llm_model"],
            show_agent_updates=sidebar_state["show_agent_updates"],
        )
        st.markdown(response)

        llm_cost_cents = meta.get("cost_cents")
        tool_cost_cents = meta.get("tool_cost_cents")
        nano = meta.get("cost_nano")

        parts: List[str] = []
        if llm_cost_cents is not None:
            parts.append(f"LLM {llm_cost_cents:.3f} ¢")
        if tool_cost_cents is not None and tool_cost_cents > 0:
            parts.append(f"tools {tool_cost_cents:.3f} ¢")

        if parts:
            suffix = f" (nano-USD: {int(nano)})" if nano is not None else ""
            st.caption("Approximate cost for this answer: " + " + ".join(parts) + suffix)

    meta = dict(meta or {})
    meta["is_user"] = False

    history.add("assistant", response, metadata=meta)
    storage.append_message(current_chat_id, "assistant", response, metadata=meta)
