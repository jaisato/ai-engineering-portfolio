"""Resiliencia: reintentos con backoff + circuit breaker + modelo de respaldo.

En producción los proveedores fallan: 429, 503, timeouts. Un gateway serio:
  - Reintenta con backoff exponencial los errores transitorios.
  - Abre un "circuito" por proveedor tras N fallos seguidos, para dejar de
    martillear un servicio caído durante un tiempo de enfriamiento.
  - Cae a un MODELO DE RESPALDO (p. ej. de Gemini a Ollama local) si el primario
    no está disponible, de modo que el usuario siga recibiendo respuesta.
"""
from __future__ import annotations

import time

from src import config
from src.providers import ProviderResponse, complete, provider_name


class CircuitBreaker:
    def __init__(self, threshold: int, cooldown: int) -> None:
        self.threshold = threshold
        self.cooldown = cooldown
        self._fails: dict[str, int] = {}
        self._open_until: dict[str, float] = {}

    def is_open(self, key: str) -> bool:
        until = self._open_until.get(key, 0.0)
        if until and time.time() < until:
            return True
        if until and time.time() >= until:      # enfriado: medio-cierra
            self._open_until.pop(key, None)
            self._fails[key] = 0
        return False

    def record_success(self, key: str) -> None:
        self._fails[key] = 0
        self._open_until.pop(key, None)

    def record_failure(self, key: str) -> None:
        self._fails[key] = self._fails.get(key, 0) + 1
        if self._fails[key] >= self.threshold:
            self._open_until[key] = time.time() + self.cooldown


_breaker = CircuitBreaker(config.CIRCUIT_FAIL_THRESHOLD, config.CIRCUIT_COOLDOWN)


def _provider_key(model: str) -> str:
    return provider_name(model)


def _call_with_retries(model: str, prompt: str) -> ProviderResponse:
    last_exc: Exception | None = None
    for attempt in range(config.MAX_RETRIES + 1):
        try:
            resp = complete(model, prompt)
            _breaker.record_success(_provider_key(model))
            return resp
        except Exception as e:                   # noqa: BLE001
            last_exc = e
            _breaker.record_failure(_provider_key(model))
            if attempt < config.MAX_RETRIES:
                time.sleep(config.RETRY_BACKOFF * (2 ** attempt))
    raise last_exc  # type: ignore[misc]


def resilient_complete(model: str, prompt: str) -> tuple[ProviderResponse, str]:
    """Devuelve (respuesta, nota). Aplica circuito y, si hace falta, modelo de respaldo."""
    note = ""
    primary_key = _provider_key(model)
    fallback_key = _provider_key(config.FALLBACK_MODEL)

    if _breaker.is_open(primary_key):
        if _breaker.is_open(fallback_key):
            raise RuntimeError(
                f"Circuito abierto para '{primary_key}' y respaldo '{fallback_key}'"
            )
        note = f"circuito abierto para '{primary_key}'; uso respaldo"
        model = config.FALLBACK_MODEL

    try:
        return _call_with_retries(model, prompt), note
    except Exception as e:
        if model != config.FALLBACK_MODEL and not _breaker.is_open(fallback_key):
            # Solo el tipo: el mensaje del proveedor (URL, cuerpo de la respuesta,
            # a veces el prompt) viajaba al cliente en el campo `reason`.
            note = f"primario falló ({type(e).__name__}); uso respaldo '{config.FALLBACK_MODEL}'"
            return _call_with_retries(config.FALLBACK_MODEL, prompt), note
        raise
