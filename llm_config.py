"""Load LLM server + model settings from YAML (config/llm.yaml by default)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

try:
    import yaml
except ImportError as e:  # pragma: no cover
    raise ImportError("Install PyYAML: pip install pyyaml") from e


def _normalize_base_url(url: str) -> str:
    u = url.rstrip("/")
    if not u.endswith("/v1"):
        u = u + "/v1"
    return u


@dataclass(frozen=True)
class LLMModelsConfig:
    chat_model_id: str
    chat_context_tokens: int
    embedding_model_id: str
    embedding_context_tokens: Optional[int]


@dataclass(frozen=True)
class LLMLoomConfig:
    rate_limit: tuple[int, float]  # (n_requests, wait_seconds)
    cost_input_per_token: float
    cost_output_per_token: float


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    api_key: str
    models: LLMModelsConfig
    lloom: LLMLoomConfig
    source_path: Path


def _get_api_key(server: dict[str, Any]) -> str:
    env_name = server.get("api_key_env") or "LM_STUDIO_API_KEY"
    if env_name and env_name in os.environ:
        return os.environ[env_name]
    return str(server.get("api_key_default") or "")


def load_llm_config(path: Optional[Path | str] = None) -> LLMConfig:
    """
    Load config from ``path``, or from ``LLM_CONFIG`` env var, or ``config/llm.yaml``
    next to this file's parent directory.
    """
    if path is None:
        path = os.environ.get("LLM_CONFIG")
    if path is None:
        path = Path(__file__).resolve().parent / "config" / "llm.yaml"
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"LLM config not found: {p}")

    with open(p, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    server = raw.get("server") or {}
    base_url = _normalize_base_url(str(server.get("base_url") or "http://localhost:1234/v1"))
    api_key = _get_api_key(server)

    m = raw.get("models") or {}
    chat = m.get("chat") or {}
    emb = m.get("embedding") or {}
    models = LLMModelsConfig(
        chat_model_id=str(chat.get("id") or "gpt-4o-mini"),
        chat_context_tokens=int(chat.get("context_tokens") or 8192),
        embedding_model_id=str(emb.get("id") or "text-embedding-3-small"),
        embedding_context_tokens=(
            int(emb["context_tokens"]) if emb.get("context_tokens") is not None else None
        ),
    )

    loom_raw = raw.get("lloom") or {}
    rl = loom_raw.get("rate_limit") or {}
    n = int(rl.get("requests_per_window") or 10)
    w = float(rl.get("window_seconds") or 1.0)
    cost_m = loom_raw.get("cost_per_million_tokens_usd") or {}
    cin = float(cost_m.get("input") or 0) / 1_000_000
    cout = float(cost_m.get("output") or 0) / 1_000_000
    lloom = LLMLoomConfig(rate_limit=(n, w), cost_input_per_token=cin, cost_output_per_token=cout)

    return LLMConfig(
        base_url=base_url,
        api_key=api_key,
        models=models,
        lloom=lloom,
        source_path=p.resolve(),
    )
