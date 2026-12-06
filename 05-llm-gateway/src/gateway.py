"""Gateway LLM: API unificada con caché semántica, routing, resiliencia y métricas.

Pipeline de cada petición:
  1. (opcional) Caché semántica: si hay un prompt parecido ya respondido -> devuelve y ahorra.
  2. Router: decide modelo (barato vs fuerte, o vía SLM).
  3. Llamada resiliente: reintentos + circuit breaker + modelo de respaldo.
  4. Guarda en caché y actualiza métricas (coste y ahorro).
  5. (opcional) Traza en Langfuse.

La lógica vive en `process_request`, una función pura reutilizable tanto por la API
FastAPI como por la evaluación de regresión (eval/ci_eval.py).
"""
from __future__ import annotations

import json
import logging
import secrets
import threading
import time
from dataclasses import asdict, dataclass

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from src import config, costs
from src.cache import SemanticCache
from src.fallback import request_error_status, resilient_complete
from src.router import route

_cache = SemanticCache()
_log = logging.getLogger("llm_gateway")

# --- Métricas globales (en memoria, con lock) ---
_lock = threading.Lock()
STATS = {
    "requests": 0,
    "cache_hits": 0,
    "total_cost_usd": 0.0,
    "total_saved_usd": 0.0,
    "by_model": {},   # model -> nº de respuestas servidas
}


@dataclass
class GatewayResult:
    response: str
    model: str
    provider: str
    cached: bool
    latency_ms: int
    cost_usd: float
    saved_usd: float
    reason: str


def _bump(model: str) -> None:
    STATS["by_model"][model] = STATS["by_model"].get(model, 0) + 1


def _cache_call(action: str, method, *args, **kwargs):
    """Llama a la caché sin dejar que su fallo tumbe la petición (devuelve None)."""
    try:
        return method(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001  # la caché es opcional: se sigue sin ella
        # Solo el tipo, como en el resto del gateway: el mensaje puede citar el prompt.
        _log.warning("No se pudo %s la caché semántica (%s); sigo sin ella",
                     action, type(exc).__name__)
        return None


def process_request(prompt: str, task_hint: str | None = None,
                    force_model: str | None = None, use_cache: bool = True) -> GatewayResult:
    t0 = time.time()

    cache_context = json.dumps([force_model, task_hint], ensure_ascii=False) if force_model or task_hint else ""

    # 1. Caché semántica. Es una optimización: si falla (el modelo de embeddings no
    # se puede descargar, una caché ilegible), la petición sigue sin ella. Antes la
    # excepción subía hasta /v1/chat y TODAS las peticiones eran un 503 «ningún
    # proveedor disponible» con el proveedor LLM perfectamente sano.
    if use_cache:
        hit = _cache_call("leer de", _cache.get, prompt, context=cache_context)
        if hit is not None:
            in_tok = costs.estimate_tokens(prompt)
            out_tok = costs.estimate_tokens(hit["response"])
            saved = costs.savings_from_cache(hit["model"], in_tok, out_tok)
            with _lock:
                STATS["requests"] += 1
                STATS["cache_hits"] += 1
                STATS["total_saved_usd"] += saved
                _bump(hit["model"])
            return GatewayResult(
                response=hit["response"], model=hit["model"], provider="cache",
                cached=True, latency_ms=int((time.time() - t0) * 1000),
                cost_usd=0.0, saved_usd=round(saved, 6),
                reason=f"hit semántico (sim={hit.get('similarity', 0):.3f})",
            )

    # 2. Routing
    if force_model:
        model, reason = force_model, "modelo forzado por el cliente"
    else:
        model, reason = route(prompt, task_hint)

    # 3. Llamada resiliente
    resp, note = resilient_complete(model, prompt)
    if note:
        reason = f"{reason}; {note}"

    # 4. Caché + métricas. Un fallo al guardar (disco lleno, embedding inválido) no
    # tira una respuesta que el proveedor ya ha cobrado.
    if use_cache:
        _cache_call("guardar en", _cache.put, prompt, resp.text, resp.model, context=cache_context)
    cost = costs.cost_usd(resp.model, resp.input_tokens, resp.output_tokens)
    saved_routing = costs.savings_from_routing(
        config.ROUTER_STRONG_MODEL, resp.model, resp.input_tokens, resp.output_tokens
    )
    with _lock:
        STATS["requests"] += 1
        STATS["total_cost_usd"] += cost
        STATS["total_saved_usd"] += saved_routing
        _bump(resp.model)

    # 5. Observabilidad opcional
    if config.LANGFUSE_ENABLED:
        _maybe_langfuse(prompt, resp, cost, reason)

    return GatewayResult(
        response=resp.text, model=resp.model, provider=resp.provider, cached=False,
        latency_ms=int((time.time() - t0) * 1000), cost_usd=round(cost, 6),
        saved_usd=round(saved_routing, 6), reason=reason,
    )


_langfuse_client = None
_langfuse_lock = threading.Lock()


def _langfuse():  # pragma: no cover
    """Cliente Langfuse único por proceso. Crear uno por petición arrancaba en cada
    llamada sus hilos de envío y su exportador, que nunca se cerraban."""
    global _langfuse_client
    with _langfuse_lock:
        if _langfuse_client is None:
            from langfuse import get_client

            _langfuse_client = get_client()
        return _langfuse_client


def _maybe_langfuse(prompt, resp, cost, reason) -> None:  # pragma: no cover
    # API de Langfuse >= 3.4 (OpenTelemetry). `Langfuse().trace(...)` era la API de
    # la 2.x y desapareció en la 3: con `langfuse>=2.50` sin techo pip instala la
    # última, la llamada lanzaba AttributeError, el except la tragaba y la
    # observabilidad quedaba apagada sin ningún aviso.
    try:
        generation = _langfuse().start_observation(
            name="gateway", as_type="generation", input=prompt, output=resp.text,
            model=resp.model,
            usage_details={"input": resp.input_tokens, "output": resp.output_tokens},
            cost_details={"total": cost},
            metadata={"provider": resp.provider, "reason": reason},
        )
        generation.end()
    except Exception:  # noqa: BLE001  # telemetría opcional: Langfuse nunca debe romper el gateway
        _log.debug("No se pudo enviar la traza a Langfuse", exc_info=True)


def stats_snapshot() -> dict:
    with _lock:
        s = dict(STATS)
        s["by_model"] = dict(STATS["by_model"])
    hits, reqs = s["cache_hits"], max(1, s["requests"])
    s["cache_hit_rate"] = round(hits / reqs, 4)
    s["total_cost_usd"] = round(s["total_cost_usd"], 6)
    s["total_saved_usd"] = round(s["total_saved_usd"], 6)
    return s


# --------------------------------------------------------------------------- #
# FastAPI
# --------------------------------------------------------------------------- #
app = FastAPI(title="LLM Gateway", version="1.0.0")
if not config.GATEWAY_API_KEY:
    _log.warning("GATEWAY_API_KEY no definido: la API queda abierta (solo para uso local).")


def require_api_key(authorization: str | None = Header(default=None)) -> None:
    expected = config.GATEWAY_API_KEY
    if not expected:
        return
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not secrets.compare_digest(token.encode(), expected.encode()):
        raise HTTPException(401, "API key inválida o ausente", headers={"WWW-Authenticate": "Bearer"})


def allowed_models() -> set[str]:
    if config.GATEWAY_ALLOWED_MODELS:
        return set(config.GATEWAY_ALLOWED_MODELS)
    return set(costs.PRICES) | {
        config.ROUTER_STRONG_MODEL, config.ROUTER_CHEAP_MODEL,
        config.FALLBACK_MODEL, config.ROUTER_SLM_MODEL,
    }


class ChatRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=config.MAX_PROMPT_CHARS)
    task_hint: str | None = Field(default=None, max_length=64)
    force_model: str | None = None
    use_cache: bool = True


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/v1/chat", dependencies=[Depends(require_api_key)])
def chat(req: ChatRequest) -> dict:
    # force_model sin restricciones permitiría a cualquier cliente elegir el modelo
    # más caro o uno arbitrario del proveedor (LiteLLM/Ollama).
    if req.force_model is not None and req.force_model not in allowed_models():
        raise HTTPException(400, "force_model no permitido")
    try:
        result = process_request(req.prompt, req.task_hint, req.force_model, req.use_cache)
    except Exception as exc:  # primario y respaldo agotados: fallo de dependencia
        status = request_error_status(exc)
        if status is not None:
            # El proveedor rechazó el prompt (400/413/422), también en el respaldo si
            # lo había: no es una caída. Con el 503 de abajo el cliente lo reintentaba
            # sin fin; sin el mensaje del proveedor, que puede citar el prompt o su URL.
            _log.info("El proveedor LLM rechazó la petición (HTTP %s)", status)
            raise HTTPException(
                status, "El proveedor LLM rechazó la petición (prompt no admitido o demasiado largo)"
            ) from exc
        # Sin esto, un proveedor caído era un 500 con la traza del SDK en el log
        # del servidor; para el cliente es un 503 sin detalles internos.
        _log.warning("Sin proveedor LLM disponible: %s", type(exc).__name__)
        raise HTTPException(503, "Ningún proveedor LLM disponible; reintenta más tarde") from exc
    return asdict(result)


@app.get("/stats", dependencies=[Depends(require_api_key)])
def stats() -> dict:
    return stats_snapshot()
