"""Resiliencia: reintentos con backoff + circuit breaker + modelo de respaldo.

En producción los proveedores fallan: 429, 503, timeouts. Un gateway serio:
  - Reintenta con backoff exponencial los errores transitorios. Los que dependen de
    la petición (400/413/422: prompt rechazado o demasiado grande) no se reintentan
    ni cuentan para el circuito, porque no dicen nada de la salud del modelo.
  - Abre un "circuito" por modelo tras N fallos seguidos, para dejar de
    martillear un modelo caído o sin cuota durante un tiempo de enfriamiento.
    Por modelo y no por proveedor: el respaldo suele ser otro modelo del mismo
    proveedor (gemini-2.5-pro -> gemini-2.5-flash) y los reintentos del primario
    no deben dejarlo inalcanzable.
  - Cae a un MODELO DE RESPALDO (p. ej. de Gemini a Ollama local) si el primario
    no está disponible, de modo que el usuario siga recibiendo respuesta.
"""
from __future__ import annotations

import threading
import time

from src import config
from src.providers import ProviderResponse, complete, provider_name


class CircuitBreaker:
    def __init__(self, threshold: int, cooldown: int) -> None:
        self.threshold = threshold
        self.cooldown = cooldown
        self._fails: dict[str, int] = {}
        self._open_until: dict[str, float] = {}
        # FastAPI ejecuta los endpoints síncronos en un pool de hilos: sin lock,
        # dos fallos simultáneos leían el mismo contador y contaban uno.
        self._lock = threading.Lock()

    def is_open(self, key: str) -> bool:
        with self._lock:
            until = self._open_until.get(key, 0.0)
            now = time.time()
            if until and now < until:
                return True
            if until:                            # enfriado: medio-cierra
                self._open_until.pop(key, None)
                self._fails[key] = 0
            return False

    def record_success(self, key: str) -> None:
        with self._lock:
            self._fails[key] = 0
            self._open_until.pop(key, None)

    def record_failure(self, key: str) -> None:
        with self._lock:
            self._fails[key] = self._fails.get(key, 0) + 1
            if self._fails[key] >= self.threshold:
                self._open_until[key] = time.time() + self.cooldown


_breaker = CircuitBreaker(config.CIRCUIT_FAIL_THRESHOLD, config.CIRCUIT_COOLDOWN)


def _breaker_key(model: str) -> str:
    """Clave del circuito: proveedor y modelo. Con la clave por proveedor, los propios
    reintentos del primario (MAX_RETRIES=2 -> 3 intentos, umbral 3) abrían el circuito
    de 'gemini' y el respaldo gemini-2.5-flash quedaba inalcanzable justo en el caso
    típico (cuota 429 por modelo)."""
    return f"{provider_name(model)}:{model}"


#: Respuestas HTTP del proveedor que dependen de la PETICIÓN, no del modelo: prompt mal
#: formado o rechazado (400), demasiado grande (413) o inválido para ese modelo (422).
#: Repetirla da lo mismo y no dicen nada de la salud del modelo.
_REQUEST_ERROR_STATUSES = frozenset({400, 413, 422})


def _http_status(exc: Exception) -> int | None:
    """Código HTTP de un error de proveedor, si lo lleva: ``code`` en google-genai,
    ``status_code`` en ollama y LiteLLM, ``response.status_code`` en httpx."""
    for value in (getattr(exc, "status_code", None), getattr(exc, "code", None),
                  getattr(getattr(exc, "response", None), "status_code", None)):
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _is_request_error(exc: Exception) -> bool:
    return _http_status(exc) in _REQUEST_ERROR_STATUSES


def request_error_status(exc: Exception) -> int | None:
    """El código (400, 413 o 422) si el proveedor rechazó la petición; None si no.

    La API lo devuelve tal cual al cliente: repetir esa petición da lo mismo, y
    un 503 «reintenta más tarde» le hacía repetirla sin fin.
    """
    status = _http_status(exc)
    return status if status in _REQUEST_ERROR_STATUSES else None


def _call_with_retries(model: str, prompt: str) -> ProviderResponse:
    last_exc: Exception | None = None
    for attempt in range(config.MAX_RETRIES + 1):
        try:
            resp = complete(model, prompt)
            _breaker.record_success(_breaker_key(model))
            return resp
        except Exception as e:
            if _is_request_error(e):
                # Ni reintento ni fallo del circuito: con MAX_RETRIES=2 y umbral 3, una sola
                # petición rechazada (p. ej. un 400 por política de contenido) abría el circuito
                # del modelo, y repetida contra el respaldo, también el suyo: 30 s de 503 para
                # todos los clientes provocados por un único prompt.
                raise
            last_exc = e
            _breaker.record_failure(_breaker_key(model))
            if attempt < config.MAX_RETRIES:
                time.sleep(config.RETRY_BACKOFF * (2 ** attempt))
    raise last_exc  # type: ignore[misc]


def resilient_complete(model: str, prompt: str) -> tuple[ProviderResponse, str]:
    """Devuelve (respuesta, nota). Aplica circuito y, si hace falta, modelo de respaldo."""
    note = ""
    primary_key = _breaker_key(model)
    fallback_key = _breaker_key(config.FALLBACK_MODEL)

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
            try:
                return _call_with_retries(config.FALLBACK_MODEL, prompt), note
            except Exception as fallback_exc:
                if _is_request_error(e) or not _is_request_error(fallback_exc):
                    raise
                # El primario solo estaba caído: que el respaldo rechace el prompt no
                # dice que el primario lo vaya a rechazar. Su error (503), no un 4xx
                # que el cliente tomaría por «no lo repitas».
                raise e from fallback_exc
        if _is_request_error(e) and (note or model != config.FALLBACK_MODEL):
            # Lo mismo si el otro modelo tenía el circuito abierto (el primario, y lo ha
            # probado solo el respaldo; o el respaldo, y solo el primario): no ha visto el
            # prompt y puede aceptarlo al recuperarse. Solo una petición dirigida al
            # propio modelo de respaldo, sin otro al que pasarla, es un rechazo definitivo.
            raise RuntimeError(
                f"'{_breaker_key(model)}' rechazó la petición y el otro modelo tiene el circuito abierto"
            ) from e
        raise
