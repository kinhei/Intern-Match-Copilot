import os
import hashlib

import requests
from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings


class HashEmbeddings(Embeddings):
    """Small deterministic embeddings for local demos and tests.

    This is not semantically strong like a hosted embedding model, but it lets
    the RAG pipeline run without paid embedding calls.
    """

    def __init__(self, dimensions: int = 64):
        self.dimensions = dimensions

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:2], "big") % self.dimensions
            vector[index] += 1.0
        length = sum(value * value for value in vector) ** 0.5
        if length == 0:
            return vector
        return [value / length for value in vector]


class OpenRouterEmbeddings(Embeddings):
    """OpenRouter embeddings client for OpenAI-compatible embedding models."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://openrouter.ai/api/v1",
        referer: str = "http://localhost:8501",
        app_title: str = "Intern Match Copilot",
    ):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.referer = referer
        self.app_title = app_title

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        response = requests.post(
            f"{self.base_url}/embeddings",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": self.referer,
                "X-OpenRouter-Title": self.app_title,
            },
            json={
                "model": self.model,
                "input": texts,
            },
            timeout=60,
        )
        response.raise_for_status()
        payload = response.json()
        return [item["embedding"] for item in payload.get("data", [])]


def get_embedding_config() -> dict[str, str]:
    """Return the configured embedding model reference for display."""
    load_dotenv()
    provider = os.getenv("EMBEDDING_PROVIDER", "local_hash").lower()
    if provider == "openrouter":
        model = os.getenv("OPENROUTER_EMBEDDING_MODEL", "openai/text-embedding-3-small")
    elif provider == "openai":
        model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    else:
        model = "HashEmbeddings"
    return {
        "embedding_provider": provider,
        "embedding_model": model,
    }


def create_embeddings() -> Embeddings:
    """Create the embedding model configured by environment variables."""
    config = get_embedding_config()
    provider = config["embedding_provider"]
    if provider == "local_hash":
        return HashEmbeddings()

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key or api_key == "your_openai_api_key_here":
            raise ValueError(
                "Set OPENAI_API_KEY to a real OpenAI API key, or use "
                "EMBEDDING_PROVIDER=local_hash for free local testing."
            )
        model = config["embedding_model"]
        return OpenAIEmbeddings(model=model)

    if provider == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY", "")
        if not api_key or api_key == "your_openrouter_api_key_here":
            raise ValueError(
                "Set OPENROUTER_API_KEY to a real OpenRouter API key, or use "
                "EMBEDDING_PROVIDER=local_hash for free local testing."
            )
        model = config["embedding_model"]
        base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
        referer = os.getenv("OPENROUTER_HTTP_REFERER", "http://localhost:8501")
        app_title = os.getenv("OPENROUTER_APP_TITLE", "Intern Match Copilot")
        return OpenRouterEmbeddings(
            api_key=api_key,
            model=model,
            base_url=base_url,
            referer=referer,
            app_title=app_title,
        )

    raise ValueError(
        f"Unsupported embedding provider: {provider}. "
        "Use EMBEDDING_PROVIDER=openrouter, EMBEDDING_PROVIDER=openai, "
        "or EMBEDDING_PROVIDER=local_hash."
    )
