"""Cliente LLM enchufable (Gemini API o Ollama). Cambiar de proveedor = cambiar una env var.
Esta abstracción es el primer ladrillo del Proyecto 5 (gateway multi-proveedor)."""
from __future__ import annotations

from functools import lru_cache

from src import config


class BaseLLM:
    def generate(self, prompt: str) -> str:  # pragma: no cover - interfaz
        raise NotImplementedError


class GeminiLLM(BaseLLM):
    def __init__(self) -> None:
        from google import genai

        if not config.GEMINI_API_KEY:
            raise SystemExit("Falta GEMINI_API_KEY en .env (consíguela en Google AI Studio).")
        self.client = genai.Client(api_key=config.GEMINI_API_KEY)
        self.model = config.GEMINI_MODEL

    def generate(self, prompt: str) -> str:
        resp = self.client.models.generate_content(model=self.model, contents=prompt)
        return (resp.text or "").strip()


class OllamaLLM(BaseLLM):
    def __init__(self) -> None:
        self.model = config.OLLAMA_MODEL

    def generate(self, prompt: str) -> str:
        import ollama

        return ollama.generate(model=self.model, prompt=prompt)["response"].strip()


@lru_cache(maxsize=1)
def get_llm() -> BaseLLM:
    provider = config.LLM_PROVIDER.lower()
    if provider == "gemini":
        return GeminiLLM()
    if provider == "ollama":
        return OllamaLLM()
    raise ValueError(f"Proveedor LLM desconocido: {provider}")
