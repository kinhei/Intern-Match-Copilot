import os
from collections.abc import Callable

import requests
from dotenv import load_dotenv


ChatFn = Callable[[str], str]


def get_llm_config() -> dict[str, str]:
    """Return the configured chat model reference for display."""
    load_dotenv()
    provider = os.getenv("LLM_PROVIDER", "openrouter").lower()
    if provider == "openrouter":
        model = os.getenv("OPENROUTER_CHAT_MODEL", "openrouter/free")
    else:
        model = "fallback"
    return {
        "llm_provider": provider,
        "llm_model": model,
    }


def create_chat_completion_fn() -> ChatFn | None:
    """Create the configured chat completion function.

    Returns None when no hosted LLM is configured so the graph can fall back to
    deterministic analysis for local testing.
    """
    config = get_llm_config()
    provider = config["llm_provider"]
    if provider != "openrouter":
        return None

    api_key = os.getenv("OPENROUTER_API_KEY", "")
    if not api_key or api_key == "your_openrouter_api_key_here":
        return None

    model = config["llm_model"]
    base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
    referer = os.getenv("OPENROUTER_HTTP_REFERER", "http://localhost:8501")
    app_title = os.getenv("OPENROUTER_APP_TITLE", "Intern Match Copilot")

    def chat(prompt: str) -> str:
        response = requests.post(
            f"{base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": referer,
                "X-OpenRouter-Title": app_title,
            },
            json={
                "model": model,
                "messages": [
                    {
                        "role": "system",
                        "content": "You analyze internship fit using only the provided evidence.",
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.2,
            },
            timeout=60,
        )
        response.raise_for_status()
        payload = response.json()
        return payload["choices"][0]["message"].get("content", "")

    return chat
