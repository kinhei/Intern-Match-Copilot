from app.rag.embeddings import get_embedding_config
from app.services.llm import get_llm_config


def test_get_llm_config_reads_openrouter_model(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_CHAT_MODEL", "openai/gpt-oss-120b")

    config = get_llm_config()

    assert config == {
        "llm_provider": "openrouter",
        "llm_model": "openai/gpt-oss-120b",
    }


def test_get_embedding_config_reads_openrouter_model(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_EMBEDDING_MODEL", "nvidia/llama-nemotron-embed-vl-1b-v2:free")

    config = get_embedding_config()

    assert config == {
        "embedding_provider": "openrouter",
        "embedding_model": "nvidia/llama-nemotron-embed-vl-1b-v2:free",
    }
