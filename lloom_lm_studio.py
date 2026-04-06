"""
Bridge LLooM's OpenAIModel to LM Studio's OpenAI-compatible local server.

LM Studio: enable the local server (e.g. http://localhost:1234) and use the
OpenAI-compatible base URL, typically http://localhost:1234/v1

Stock ``text_lloom`` uses ``setup_llm_fn(api_key)`` with no ``base_url``.
This module supplies custom ``setup_fn`` callables that pass ``base_url``.

Important:
- Set ``OpenAIModel(..., name=...)`` to the model id LM Studio expects
  (often the loaded model name shown in the UI).
- For token counting / truncation, ``tiktoken.encoding_for_model(model.name)``
  may fail if ``name`` is not a known OpenAI id. Options:
  (a) Use a name that exists in tiktoken (e.g. gpt-4o-mini) only for truncation,
      while your server maps requests — fragile; or
  (b) Pass explicit ``context_window``, ``cost``, ``rate_limit`` and subclass
      OpenAIModel to override ``truncate_fn`` to use ``cl100k_base`` (not included
      here — keep pipeline on OpenAI API for production fidelity).

Embedding step in LLooM uses ``OpenAIEmbedModel``; LM Studio must expose a
compatible ``/embeddings`` endpoint for the same ``base_url``, or use OpenAI
for embeddings only.

Environment (used when no config file):
  LM_STUDIO_BASE_URL  default http://localhost:1234/v1
  LM_STUDIO_API_KEY   default lm-studio (LM Studio often ignores this)
  LLM_CONFIG          optional path to YAML (default: config/llm.yaml)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from openai import AsyncOpenAI, OpenAI

if TYPE_CHECKING:
    from llm_config import LLMConfig


def _base_and_key(
    api_key: str | None,
    base_url: str | None,
) -> tuple[str, str]:
    base = (base_url or os.environ.get("LM_STUDIO_BASE_URL") or "http://localhost:1234/v1").rstrip("/")
    if not base.endswith("/v1"):
        base = base + "/v1"
    key = api_key if api_key is not None else os.environ.get("LM_STUDIO_API_KEY", "lm-studio")
    return base, key


def setup_lm_studio_llm(api_key: str | None = None, base_url: str | None = None):
    base, key = _base_and_key(api_key, base_url)
    return AsyncOpenAI(api_key=key, base_url=base)


def setup_lm_studio_embed(api_key: str | None = None, base_url: str | None = None):
    base, key = _base_and_key(api_key, base_url)
    return OpenAI(api_key=key, base_url=base)


def load_config(path: Optional[Path | str] = None) -> "LLMConfig":
    from llm_config import load_llm_config

    return load_llm_config(path)


def setup_lm_studio_llm_from_config(cfg: "LLMConfig"):
    return setup_lm_studio_llm(api_key=cfg.api_key, base_url=cfg.base_url)


def setup_lm_studio_embed_from_config(cfg: "LLMConfig"):
    return setup_lm_studio_embed(api_key=cfg.api_key, base_url=cfg.base_url)


def build_lloom_models_from_config(cfg: "LLMConfig"):
    """
    Build text_lloom OpenAIModel + OpenAIEmbedModel using config/llm.yaml
    and LM Studio-compatible clients (custom setup_fn).
    """
    from text_lloom.llm import OpenAIModel, OpenAIEmbedModel

    m = cfg.models
    loom = cfg.lloom
    chat_cost = (loom.cost_input_per_token, loom.cost_output_per_token)
    embed_cost = (loom.cost_input_per_token, 0.0)

    def setup_chat(api_key: str | None):
        return setup_lm_studio_llm(api_key=api_key, base_url=cfg.base_url)

    def setup_embed(api_key: str | None):
        return setup_lm_studio_embed(api_key=api_key, base_url=cfg.base_url)

    chat = OpenAIModel(
        name=m.chat_model_id,
        api_key=cfg.api_key,
        setup_fn=setup_chat,
        context_window=m.chat_context_tokens,
        cost=chat_cost,
        rate_limit=loom.rate_limit,
    )
    embed = OpenAIEmbedModel(
        name=m.embedding_model_id,
        api_key=cfg.api_key,
        setup_fn=setup_embed,
        cost=embed_cost,
    )
    return chat, embed
