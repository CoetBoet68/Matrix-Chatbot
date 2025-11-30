from typing import Dict

EMBED_MODEL_PRICES_USD_PER_1M = {
    "text-embedding-3-small": 0.02,
    "text-embedding-3-large": 0.13,
    "text-embedding-ada-002": 0.10,
}

LLM_PRICING: Dict[str, Dict[str, float]] = {
    "gpt-4.1-nano": {
        "input_usd_per_1k_tokens": 0.00010,
        "output_usd_per_1k_tokens": 0.00010,
    },
    "gpt-4.1-mini": {
        "input_usd_per_1k_tokens": 0.00015,
        "output_usd_per_1k_tokens": 0.00060,
    },
    "gpt-4.1": {
        "input_usd_per_1k_tokens": 0.005,
        "output_usd_per_1k_tokens": 0.015,
    },
}

DEFAULT_LLM_PRICING: Dict[str, float] = {
    "input_usd_per_1k_tokens": 0.0005,
    "output_usd_per_1k_tokens": 0.0015,
}