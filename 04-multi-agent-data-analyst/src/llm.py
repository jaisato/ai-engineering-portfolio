"""Abstracción LLM reutilizada del Proyecto 1 (Gemini | Ollama)."""
from __future__ import annotations

from functools import lru_cache

from src import config


class BaseLLM:
    def generate(self, prompt: str) -> str:  # pragma: no cover
        raise NotImplementedError


class GeminiLLM(BaseLLM):
    def __init__(self) -> None:
        from google import genai

        if not config.GEMINI_API_KEY:
            raise SystemExit("Falta GEMINI_API_KEY en .env.")
        self.client = genai.Client(api_key=config.GEMINI_API_KEY)
        self.model = config.GEMINI_MODEL

    def generate(self, prompt: str) -> str:
        r = self.client.models.generate_content(model=self.model, contents=prompt)
        return (r.text or "").strip()


class OllamaLLM(BaseLLM):
    def __init__(self) -> None:
        self.model = config.OLLAMA_MODEL

    def generate(self, prompt: str) -> str:
        import ollama

        return ollama.generate(model=self.model, prompt=prompt)["response"].strip()


@lru_cache(maxsize=1)
def get_llm() -> BaseLLM:
    return GeminiLLM() if config.LLM_PROVIDER == "gemini" else OllamaLLM()
