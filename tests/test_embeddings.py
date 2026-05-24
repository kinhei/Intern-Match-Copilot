import pytest
from langchain_openai import OpenAIEmbeddings

from app.rag.embeddings import HashEmbeddings, OpenRouterEmbeddings, create_embeddings


def test_create_embeddings_uses_local_hash_provider(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local_hash")

    embeddings = create_embeddings()

    assert isinstance(embeddings, HashEmbeddings)


def test_create_embeddings_rejects_unknown_provider(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "unknown")

    with pytest.raises(ValueError, match="Unsupported embedding provider"):
        create_embeddings()


def test_create_embeddings_rejects_placeholder_openai_key(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "your_openai_api_key_here")

    with pytest.raises(ValueError, match="Set OPENAI_API_KEY to a real OpenAI API key"):
        create_embeddings()


def test_create_embeddings_uses_openai_provider(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

    embeddings = create_embeddings()

    assert isinstance(embeddings, OpenAIEmbeddings)


def test_create_embeddings_uses_openrouter_provider(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("OPENROUTER_EMBEDDING_MODEL", "nvidia/llama-nemotron-embed-vl-1b-v2:free")

    embeddings = create_embeddings()

    assert isinstance(embeddings, OpenRouterEmbeddings)
    assert embeddings.model == "nvidia/llama-nemotron-embed-vl-1b-v2:free"
    assert embeddings.referer == "http://localhost:8501"
    assert embeddings.app_title == "Intern Match Copilot"


def test_openrouter_embeddings_posts_plain_text_batch(monkeypatch):
    posted = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "data": [
                    {"embedding": [0.1, 0.2]},
                    {"embedding": [0.3, 0.4]},
                ]
            }

    def fake_post(url, headers, json, timeout):
        posted["url"] = url
        posted["headers"] = headers
        posted["json"] = json
        posted["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr("app.rag.embeddings.requests.post", fake_post)
    embeddings = OpenRouterEmbeddings(
        api_key="test-openrouter-key",
        model="nvidia/llama-nemotron-embed-vl-1b-v2:free",
    )

    vectors = embeddings.embed_documents(["first text", "second text"])

    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert posted["url"] == "https://openrouter.ai/api/v1/embeddings"
    assert posted["json"] == {
        "model": "nvidia/llama-nemotron-embed-vl-1b-v2:free",
        "input": ["first text", "second text"],
    }
