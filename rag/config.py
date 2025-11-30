from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Any

import yaml

CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


@dataclass(frozen=True)
class RagSettings:
    top_k: int
    embedding_model: str
    llm_default: str
    llm_choices: List[str]


def _load_yaml_config() -> RagSettings:

    raw = yaml.safe_load(CONFIG_PATH.read_text())
    if not isinstance(raw, dict):
        raise ValueError("config.yaml must contain a top-level YAML mapping")

    def _req(key: str) -> Any:
        if key not in raw:
            raise KeyError(f"Missing required config.yaml key: {key}")
        return raw[key]

    top_k = int(_req("top_k"))
    embedding_model = str(_req("embedding_model"))
    llm_default = str(_req("llm_default"))
    llm_choices_raw = raw.get("llm_choices") or [llm_default]

    if not isinstance(llm_choices_raw, list):
        raise ValueError("config.yaml: llm_choices must be a list of strings")
    llm_choices = [str(m) for m in llm_choices_raw]

    return RagSettings(
        top_k=top_k,
        embedding_model=embedding_model,
        llm_default=llm_default,
        llm_choices=llm_choices,
    )


settings = _load_yaml_config()
