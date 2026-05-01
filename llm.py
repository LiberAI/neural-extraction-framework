"""OpenAI-compatible LLM client wrapper."""

import os
from typing import Optional

from openai import OpenAI


def make_client(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> OpenAI:
    base_url = base_url or os.environ.get("OPENAI_BASE_URL") or None
    api_key = api_key or os.environ.get("OPENAI_API_KEY") or ""
    if not api_key:
        if not base_url:
            raise RuntimeError("OPENAI_API_KEY is not set (check .env)")
        # Local OpenAI-compatible servers (vLLM, llama.cpp, Ollama) often don't
        # need auth, but the SDK requires a non-empty string.
        api_key = "not-needed"
    return OpenAI(api_key=api_key, base_url=base_url)


def get_model() -> str:
    model = os.environ.get("OPENAI_MODEL")
    if not model:
        raise RuntimeError("OPENAI_MODEL is not set (check .env)")
    return model


def get_temperature() -> float:
    return float(os.environ.get("NEF_TEMPERATURE", "0"))
