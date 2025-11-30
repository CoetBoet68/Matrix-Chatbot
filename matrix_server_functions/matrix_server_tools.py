from __future__ import annotations

import asyncio
import sys
from typing import List, Optional

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.tools import load_mcp_tools

_TOOLS: Optional[List[BaseTool]] = None


async def _load_matrix_server_tools_async() -> List[BaseTool]:
    global _TOOLS
    if _TOOLS is not None:
        return _TOOLS

    connection = {
        "command": sys.executable,
        "args": ["-m", "matrix_server_functions.server"],
        "transport": "stdio",
    }

    tools = await load_mcp_tools(
        session=None,
        connection=connection,
        server_name="matrix-homeserver",
    )
    _TOOLS = tools
    return tools


def _run(coro):
    try:
        return asyncio.run(coro)
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()


def get_matrix_server_tools_sync() -> List[BaseTool]:
    return _run(_load_matrix_server_tools_async())
