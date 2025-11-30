from __future__ import annotations

import asyncio
from typing import List

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from .github_mcp_client import build_github_mcp_client

READONLY_TOOL_NAMES = {
    "get_file_contents",
    "get_latest_release",
    "get_release_by_tag",
    "list_pull_requests",
    "pull_request_read",
    "search_pull_requests",
    "list_issues",
    "issue_read",
    "search_issues",
    "list_branches",
    "get_commit",
    "list_commits",
}


async def aget_github_readonly_tools() -> List[BaseTool]:
    client: MultiServerMCPClient = build_github_mcp_client()
    all_tools = await client.get_tools()

    readonly: List[BaseTool] = []
    for t in all_tools:
        name = getattr(t, "name", "")
        if name in READONLY_TOOL_NAMES:
            readonly.append(t)
    return readonly


def get_github_readonly_tools_sync() -> List[BaseTool]:
    return asyncio.run(aget_github_readonly_tools())
