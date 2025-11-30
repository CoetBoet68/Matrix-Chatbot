from __future__ import annotations

from typing import List, Optional

from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.tools import BaseTool

from rag.config import settings as rag_settings
from rag.rag_tool import build_matrix_spec_rag_tool
from history.message_history import ChatMessage


def _build_rag_tools(
    enable_rag: bool,
    collection_name: str,
    llm_model: str,
    chroma_path: str,
) -> List[BaseTool]:
    tools: List[BaseTool] = []
    if enable_rag:
        if not chroma_path:
            raise ValueError("chroma_path is required when RAG is enabled.")
        tools.append(
            build_matrix_spec_rag_tool(
                collection_name=collection_name,
                llm_model=llm_model,
                persist_directory=chroma_path,
            )
        )
    return tools


def build_agent(
    enable_rag: bool,
    collection_name: str,
    enable_github: bool,
    llm_model: Optional[str] = None,
    chroma_path: Optional[str] = None,
    github_tools: Optional[List[BaseTool]] = None,
    enable_matrix_mcp: bool = False,
    matrix_mcp_tools: Optional[List[BaseTool]] = None,
):
    chosen_llm = llm_model or rag_settings.llm_default

    tools: List[BaseTool] = []
    tools.extend(
        _build_rag_tools(
            enable_rag=enable_rag,
            collection_name=collection_name,
            llm_model=chosen_llm,
            chroma_path=chroma_path or "",
        )
    )

    if enable_github and github_tools:
        tools.extend(github_tools)

    if enable_matrix_mcp and matrix_mcp_tools:
        tools.extend(matrix_mcp_tools)

    llm = ChatOpenAI(
        model=chosen_llm,
        temperature=0.1,
    )

    agent = create_react_agent(
        model=llm,
        tools=tools,
    )
    return agent


def lc_messages_from_history(history_window: List[ChatMessage]) -> List[BaseMessage]:
    lc_messages: List[BaseMessage] = []
    for msg in history_window:
        if msg.role == "user":
            lc_messages.append(HumanMessage(content=msg.content))
        elif msg.role == "assistant":
            lc_messages.append(AIMessage(content=msg.content))
    return lc_messages
