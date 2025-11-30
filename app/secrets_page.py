from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Optional

import os
import streamlit as st

ENV_FILE_NAME = ".env"
ENV_KEYS = [
    "OPENAI_API_KEY",
    "GITHUB_TOOLSETS",
    "GITHUB_PERSONAL_ACCESS_TOKEN",
]


def _env_file_path() -> Path:
    return Path(__file__).resolve().parent.parent / ENV_FILE_NAME


def _load_env_file() -> Dict[str, str]:
    env: Dict[str, str] = {}
    path = _env_file_path()
    if not path.exists():
        return env

    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key.strip()] = value.strip()
    return env


def _save_env_file(values: Dict[str, str]) -> None:
    path = _env_file_path()
    lines = [f"{k}={v}" for k, v in values.items()]
    path.write_text("\n".join(lines) + "\n")


def _get_initial_value(key: str, file_env: Dict[str, str]) -> str:
    return os.getenv(key) or file_env.get(key, "")


def render_secrets_page(on_back: Optional[Callable[[], None]] = None) -> None:
    st.title("Secrets")

    if on_back is not None:
        if st.button("← Back to main menu"):
            on_back()
            return

    st.markdown(
        "Configure runtime secrets and tokens. "
        "Values are loaded from the current environment or the project `.env` file. "
        "Saving will update both the running process environment and the `.env` file."
    )

    file_env = _load_env_file()

    initial_openai = _get_initial_value("OPENAI_API_KEY", file_env)
    initial_toolsets = _get_initial_value("GITHUB_TOOLSETS", file_env)
    initial_pat = _get_initial_value("GITHUB_PERSONAL_ACCESS_TOKEN", file_env)

    with st.form("secrets_form"):
        st.subheader("OpenAI")

        openai_api_key = st.text_input(
            "OPENAI_API_KEY",
            value=initial_openai,
            type="password",
            help="API key used for LLM and embedding calls.",
        )

        st.subheader("GitHub MCP / tools")

        github_toolsets = st.text_input(
            "GITHUB_TOOLSETS",
            value=initial_toolsets,
            help="Comma-separated list of enabled GitHub toolsets "
                 "(e.g. repos,pull_requests,issues).",
        )

        github_pat = st.text_input(
            "GITHUB_PERSONAL_ACCESS_TOKEN",
            value=initial_pat,
            type="password",
            help="GitHub PAT used by the GitHub MCP server.",
        )

        submitted = st.form_submit_button("Save to environment")

    if not submitted:
        return

    new_env = dict(file_env)

    new_env["OPENAI_API_KEY"] = openai_api_key or ""
    new_env["GITHUB_TOOLSETS"] = github_toolsets or ""
    new_env["GITHUB_PERSONAL_ACCESS_TOKEN"] = github_pat or ""

    for key in ENV_KEYS:
        os.environ[key] = new_env.get(key, "")

    try:
        _save_env_file(new_env)
    except Exception as e:
        st.error(f"Failed to write .env file: {e}")
        return

    st.success(
        f"Secrets saved to environment and `{ENV_FILE_NAME}` at "
        f"{_env_file_path().as_posix()}."
    )
