"""Enrutado inteligente de peticiones a modelos.

Dos modos:
  - rules: heurísticas (longitud + palabras clave + pista de tarea). Rápido, gratis,
    determinista. Suficiente para la mayoría de casos.
  - slm: delega la clasificación "simple vs complejo" en un modelo pequeño (p. ej. el
    SLM afinado del Proyecto 2 servido por Ollama). Es la sinergia entre proyectos:
    el clasificador barato decide a quién mandar la petición cara.

Devuelve (modelo, motivo) para que la decisión sea trazable y explicable.
"""
from __future__ import annotations

from src import config

# Señales de complejidad: si aparecen, conviene el modelo fuerte.
_COMPLEX_HINTS = (
    "razona", "demuestra", "analiza en profundidad", "paso a paso", "compara",
    "diseña", "arquitectura", "estrategia", "optimiza", "prueba matemática",
    "reason", "prove", "analyze", "design", "step by step", "trade-off",
)
# Tareas que casi siempre puede atender el modelo barato/SLM.
_SIMPLE_TASKS = {"classify", "extract", "format", "summarize_short", "faq", "simple"}


def _route_rules(prompt: str, task_hint: str | None) -> tuple[str, str]:
    if task_hint and task_hint.lower() in _SIMPLE_TASKS:
        return config.ROUTER_CHEAP_MODEL, f"tarea '{task_hint}' -> modelo barato"
    low = prompt.lower()
    if any(h in low for h in _COMPLEX_HINTS):
        return config.ROUTER_STRONG_MODEL, "señales de complejidad en el prompt"
    if len(prompt) > config.ROUTER_LENGTH_THRESHOLD:
        return config.ROUTER_STRONG_MODEL, f"prompt largo (>{config.ROUTER_LENGTH_THRESHOLD} chars)"
    return config.ROUTER_CHEAP_MODEL, "prompt corto y sin señales de complejidad"


_SLM_PROMPT = (
    "Clasifica la dificultad de esta petición para un LLM. Responde SOLO con una "
    "palabra: SIMPLE o COMPLEJA.\n\nPETICIÓN:\n{prompt}\n\nDIFICULTAD:"
)


def _route_slm(prompt: str, task_hint: str | None) -> tuple[str, str]:
    """Usa el SLM como clasificador de dificultad (con caída elegante a reglas)."""
    try:
        from src.providers import complete

        out = complete(config.ROUTER_SLM_MODEL, _SLM_PROMPT.format(prompt=prompt[:1200]))
        verdict = out.text.strip().upper()
        if "COMPLE" in verdict:
            return config.ROUTER_STRONG_MODEL, "SLM clasificó como COMPLEJA"
        return config.ROUTER_CHEAP_MODEL, "SLM clasificó como SIMPLE"
    except Exception as e:  # noqa: BLE001  # si el SLM no está disponible, no rompemos: reglas.
        model, reason = _route_rules(prompt, task_hint)
        # Solo el tipo: `reason` llega al cliente en la respuesta, y el mensaje de
        # la excepción trae la URL de Ollama o el cuerpo de error del proveedor
        # (la misma fuga que ya se cerró en el respaldo de fallback.py).
        return model, f"SLM no disponible ({type(e).__name__}); fallback a reglas: {reason}"


def route(prompt: str, task_hint: str | None = None) -> tuple[str, str]:
    if config.ROUTER_MODE == "slm":
        return _route_slm(prompt, task_hint)
    return _route_rules(prompt, task_hint)
