"""Tests for llm_config loader."""

from pathlib import Path

import pytest

import llm_config as lc


def test_load_default_config():
    cfg = lc.load_llm_config(Path(__file__).resolve().parent.parent / "config" / "llm.yaml")
    assert cfg.base_url.endswith("/v1")
    assert cfg.models.chat_model_id == "openai/gpt-oss-20b"
    assert cfg.models.chat_context_tokens == 131072
    assert cfg.lloom.rate_limit[0] >= 1


def test_normalize_base_url():
    assert lc._normalize_base_url("http://localhost:1234").endswith("/v1")
    assert lc._normalize_base_url("http://localhost:1234/v1").endswith("/v1")
