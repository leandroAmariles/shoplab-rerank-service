import pytest
from pydantic import ValidationError

from app.core.config import DEFAULT_MODEL_NAME, DEFAULT_MODEL_REVISION, Settings


def test_defaults_are_the_documented_ones():
    settings = Settings()

    assert settings.model_name == DEFAULT_MODEL_NAME
    assert settings.model_revision == DEFAULT_MODEL_REVISION
    assert len(DEFAULT_MODEL_REVISION) == 40
    assert (settings.max_candidates, settings.max_text_length, settings.max_query_length) == (50, 8000, 2000)
    assert (settings.batch_size, settings.max_tokens, settings.torch_threads) == (16, 512, 0)


def test_the_environment_overrides_and_an_empty_value_is_ignored(monkeypatch):
    monkeypatch.setenv("RERANK_MAX_CANDIDATES", "20")
    monkeypatch.setenv("RERANK_BATCH_SIZE", "")

    settings = Settings()

    assert settings.max_candidates == 20
    assert settings.batch_size == 16


@pytest.mark.parametrize(
    "name,value", [("MAX_TOKENS", "513"), ("MAX_TOKENS", "4"), ("MAX_CANDIDATES", "0"), ("TORCH_THREADS", "-1")]
)
def test_invalid_limits_are_rejected(monkeypatch, name, value):
    monkeypatch.setenv(f"RERANK_{name}", value)

    with pytest.raises(ValidationError):
        Settings()
