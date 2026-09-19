"""Estimación de coste por petición y del ahorro obtenido.

El "entregable de negocio" de un gateway es poder decir cuánto dinero ahorras con
la caché y con el routing a modelos baratos. Aquí mantenemos una tabla de precios
(USD por 1M de tokens) y utilidades para estimar coste y ahorro.

Los precios cambian: trátalos como configurables y actualízalos desde la web del
proveedor antes de presentar cifras.
"""
from __future__ import annotations

# (precio_input_por_1M, precio_output_por_1M) en USD. Valores de referencia; verifica.
PRICES: dict[str, tuple[float, float]] = {
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    # Modelos locales (Ollama): coste marginal ~0 (electricidad aparte).
    "ollama/qwen3:4b": (0.0, 0.0),
    "ollama/qwen3:8b": (0.0, 0.0),
}

DEFAULT_PRICE = (0.50, 1.50)  # para modelos no listados


def _price(model: str) -> tuple[float, float]:
    return PRICES.get(model, DEFAULT_PRICE)


def estimate_tokens(text: str) -> int:
    """Heurística barata cuando el proveedor no devuelve uso real (~4 chars/token)."""
    return max(1, len(text) // 4)


def cost_usd(model: str, in_tokens: int, out_tokens: int) -> float:
    pin, pout = _price(model)
    return (in_tokens / 1_000_000) * pin + (out_tokens / 1_000_000) * pout


def savings_from_cache(model: str, in_tokens: int, out_tokens: int) -> float:
    """Lo que habría costado servir esta respuesta con el modelo (ahorrado por el hit)."""
    return cost_usd(model, in_tokens, out_tokens)


def savings_from_routing(strong_model: str, used_model: str,
                         in_tokens: int, out_tokens: int) -> float:
    """Diferencia entre el coste del modelo fuerte y el modelo realmente usado."""
    delta = cost_usd(strong_model, in_tokens, out_tokens) - cost_usd(used_model, in_tokens, out_tokens)
    return max(0.0, delta)
