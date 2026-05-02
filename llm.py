"""LLM client wrapper. Routes by model prefix:

  local/<name>     -> OPENAI_BASE_URL + OPENAI_API_KEY (Ollama / vLLM / etc.)
  <provider>/<x>   -> OpenRouter at https://openrouter.ai/api/v1 + OPENROUTER_API_KEY

The model name passed to chat.completions.create() has the `local/` prefix
stripped (Ollama doesn't know that prefix); for OpenRouter the original
"<provider>/<name>" string is what the API expects.
"""

import functools
import os
from typing import Tuple

from openai import OpenAI


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
LOCAL_PREFIX = "local/"


def get_model_spec() -> Tuple[str, str]:
    """Return (provider, model_name_for_api). Provider is 'local' or 'openrouter'."""
    raw = (os.environ.get("OPENAI_MODEL") or "").strip()
    if not raw:
        raise RuntimeError("OPENAI_MODEL is not set (check .env)")
    if raw.startswith(LOCAL_PREFIX):
        return ("local", raw[len(LOCAL_PREFIX):])
    return ("openrouter", raw)


def get_model() -> str:
    return get_model_spec()[1]


def is_local_model() -> bool:
    return get_model_spec()[0] == "local"


def get_temperature() -> float:
    return float(os.environ.get("NEF_TEMPERATURE", "0"))


@functools.lru_cache(maxsize=2)
def _client_for(provider: str) -> OpenAI:
    if provider == "local":
        base_url = os.environ.get("OPENAI_BASE_URL") or None
        if not base_url:
            raise RuntimeError("OPENAI_BASE_URL must be set for local/ models")
        api_key = os.environ.get("OPENAI_API_KEY") or "not-needed"
        return OpenAI(api_key=api_key, base_url=base_url)
    if provider == "openrouter":
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY must be set for non-local/ models")
        return OpenAI(api_key=api_key, base_url=OPENROUTER_BASE_URL)
    raise ValueError(f"unknown provider: {provider}")


def make_client() -> OpenAI:
    return _client_for(get_model_spec()[0])
