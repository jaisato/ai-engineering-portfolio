"""Abstracción multi-proveedor.

Un mismo interfaz `complete(model, prompt)` enruta a Gemini (API de Google AI Studio)
o a Ollama (local), según el nombre del modelo. Es la misma idea de abstracción del
Proyecto 1, ampliada a varios backends. Opcionalmente puedes delegar en LiteLLM para
cubrir muchos más proveedores con un único cliente.
"""
from __future__ import annotations

from dataclasses import dataclass

from src import config
from src.costs import estimate_tokens


@dataclass
class ProviderResponse:
    text: str
    model: str
    provider: str
    input_tokens: int
    output_tokens: int
    cached: bool = False


class GeminiProvider:
    name = "gemini"

    def __init__(self) -> None:
        from google import genai

        if not config.GEMINI_API_KEY:
            raise RuntimeError("Falta GEMINI_API_KEY para usar modelos Gemini.")
        self.client = genai.Client(api_key=config.GEMINI_API_KEY)

    def complete(self, model: str, prompt: str) -> ProviderResponse:
        r = self.client.models.generate_content(model=model, contents=prompt)
        text = (r.text or "").strip()
        # Uso real si el SDK lo expone; si no, estimamos.
        usage = getattr(r, "usage_metadata", None)
        in_tok = getattr(usage, "prompt_token_count", None) or estimate_tokens(prompt)
        out_tok = getattr(usage, "candidates_token_count", None) or estimate_tokens(text)
        return ProviderResponse(text, model, self.name, in_tok, out_tok)


class OllamaProvider:
    name = "ollama"

    def complete(self, model: str, prompt: str) -> ProviderResponse:
        import ollama

        client = ollama.Client(host=config.OLLAMA_HOST)
        real_model = model[7:] if model.startswith(("ollama/", "ollama:")) else model
        r = client.generate(model=real_model, prompt=prompt)
        text = r["response"].strip()
        in_tok = r.get("prompt_eval_count") or estimate_tokens(prompt)
        out_tok = r.get("eval_count") or estimate_tokens(text)
        return ProviderResponse(text, model, self.name, in_tok, out_tok)


class LiteLLMProvider:
    """Opcional: un único cliente para decenas de proveedores (OpenAI, Anthropic, etc.)."""
    name = "litellm"

    def complete(self, model: str, prompt: str) -> ProviderResponse:
        import litellm

        r = litellm.completion(model=model, messages=[{"role": "user", "content": prompt}])
        text = r["choices"][0]["message"]["content"].strip()
        usage = r.get("usage", {}) or {}
        in_tok = usage.get("prompt_tokens") or estimate_tokens(prompt)
        out_tok = usage.get("completion_tokens") or estimate_tokens(text)
        return ProviderResponse(text, model, self.name, in_tok, out_tok)


# Caché de instancias de proveedor (perezosa).
_instances: dict[str, object] = {}


def _get(provider_cls):
    key = provider_cls.name
    if key not in _instances:
        _instances[key] = provider_cls()
    return _instances[key]


def provider_name(model: str) -> str:
    """Identify the provider without constructing clients or reading credentials."""
    if model.startswith("gemini"):
        return "gemini"
    if model.startswith(("ollama/", "ollama:")):
        return "ollama"
    return "litellm"


def resolve_provider(model: str):
    providers = {"gemini": GeminiProvider, "ollama": OllamaProvider, "litellm": LiteLLMProvider}
    return _get(providers[provider_name(model)])


def complete(model: str, prompt: str) -> ProviderResponse:
    return resolve_provider(model).complete(model, prompt)
