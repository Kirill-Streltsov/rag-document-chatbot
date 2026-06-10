"""Factory selection + error-path tests.

These stay offline: they only exercise backend selection and the guardrails that
raise before any network call or model download happens.
"""

from __future__ import annotations

import pytest

from ragchat.config import Config
from ragchat.embeddings import build_embeddings, e5_prompts
from ragchat.llm import build_llm


def test_embeddings_openai_without_key_raises():
    with pytest.raises(ValueError, match="OpenAI API key"):
        build_embeddings(Config(embedding_backend="openai", openai_api_key=""))


def test_embeddings_unknown_backend_raises():
    with pytest.raises(ValueError, match="Unknown embedding_backend"):
        build_embeddings(Config(embedding_backend="bogus"))  # type: ignore[arg-type]


def test_llm_openai_without_key_raises():
    with pytest.raises(ValueError, match="OpenAI API key"):
        build_llm(Config(llm_backend="openai", openai_api_key=""))


def test_llm_hf_without_token_raises():
    with pytest.raises(ValueError, match="HuggingFace token"):
        build_llm(Config(llm_backend="huggingface", hf_token=""))


def test_llm_groq_without_key_raises():
    with pytest.raises(ValueError, match="Groq API key"):
        build_llm(Config(llm_backend="groq", groq_api_key=""))


def test_llm_groq_uses_openai_compatible_endpoint():
    llm = build_llm(Config(llm_backend="groq", groq_api_key="gsk_test"))
    assert llm.openai_api_base == "https://api.groq.com/openai/v1"
    assert llm.model_name == "openai/gpt-oss-20b"
    assert llm.reasoning_effort == "low"


def test_llm_unknown_backend_raises():
    with pytest.raises(ValueError, match="Unknown llm_backend"):
        build_llm(Config(llm_backend="bogus"))  # type: ignore[arg-type]


def test_e5_models_get_query_and_passage_prefixes():
    assert e5_prompts("intfloat/multilingual-e5-small") == ("query: ", "passage: ")
    assert e5_prompts("intfloat/e5-base-v2") == ("query: ", "passage: ")


def test_other_models_get_no_prefixes():
    assert e5_prompts("sentence-transformers/all-MiniLM-L6-v2") is None
    assert e5_prompts("BAAI/bge-small-en-v1.5") is None


def test_default_embedding_model_is_multilingual():
    assert e5_prompts(Config().hf_embedding_model) is not None
