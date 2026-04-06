import os

import pytest

from lloom_lm_studio import setup_lm_studio_embed, setup_lm_studio_llm


def test_lm_studio_clients_use_base_url(monkeypatch):
    monkeypatch.setenv("LM_STUDIO_BASE_URL", "http://127.0.0.1:9999/v1")
    llm = setup_lm_studio_llm("k")
    assert str(llm.base_url).rstrip("/").endswith("/v1")
    emb = setup_lm_studio_embed("k")
    assert str(emb.base_url).rstrip("/").endswith("/v1")
