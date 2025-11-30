from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Any

from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(ENV_PATH)


def build_github_mcp_client() -> MultiServerMCPClient:
    pat = os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN")
    if not pat:
        raise RuntimeError(
            "GITHUB_PERSONAL_ACCESS_TOKEN is not set. "
            "Check your .env in the repo root."
        )

    base_env = dict(os.environ)
    base_env["GITHUB_PERSONAL_ACCESS_TOKEN"] = pat

    toolsets = os.getenv("GITHUB_TOOLSETS")
    if toolsets:
        base_env["GITHUB_TOOLSETS"] = toolsets

    server_config: Dict[str, Dict[str, Any]] = {
        "github": {
            "command": "docker",
            "args": [
                "run",
                "-i",
                "--rm",
                "-e",
                "GITHUB_PERSONAL_ACCESS_TOKEN",
                "-e",
                "GITHUB_TOOLSETS",
                "ghcr.io/github/github-mcp-server",
            ],
            "transport": "stdio",
            "env": base_env,
        }
    }

    return MultiServerMCPClient(server_config)
