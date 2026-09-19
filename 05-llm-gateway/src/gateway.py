"""Gateway LLM: API unificada con caché semántica, routing, resiliencia y métricas.

Pipeline de cada petición:
  1. (opcional) Caché semántica: si hay un prompt parecido ya respondido -> devuelve y ahorra.
  2. Router: decide modelo (barato vs fuerte, o vía SLM).
  3. Llamada resiliente: reintentos + circuit breaker + modelo de respaldo.
  4. Guarda en caché y actualiza métricas (coste y ahorro).
  5. (opcional) Traza en Langfuse.

La lógica vive en `process_request`, una función pura reutilizable tanto por la API
FastAPI como por la evaluación de regresión en CI (eval/ci_eval.py).
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass

from fastapi import FastAPI
from pydantic import BaseModel

from src import config, costs
from src.cache import SemanticCache
from src.fallback import resilient_complete
from src.router import route

_cache = SemanticCache()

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


def process_request(prompt: str, task_hint: str | None = None,
                    force_model: str | None = None, use_cache: bool = True) -> GatewayResult:
    t0 = time.time()

    cache_context = json.dumps([force_model, task_hint], ensure_ascii=False) if force_model or task_hint else ""

    # 1. Caché semántica
    if use_cache:
        hit = _cache.get(prompt, context=cache_context)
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

    # 4. Caché + métricas
    if use_cache:
        _cache.put(prompt, resp.text, resp.model, context=cache_context)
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


def _maybe_langfuse(prompt, resp, cost, reason) -> None:  # pragma: no cover
    try:
        from langfuse import Langfuse

        lf = Langfuse()
        lf.trace(name="gateway", input=prompt, output=resp.text,
                 metadata={"model": resp.model, "provider": resp.provider,
                           "cost_usd": cost, "reason": reason})
    except Exception:
        pass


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


class ChatRequest(BaseModel):
    prompt: str
    task_hint: str | None = None
    force_model: str | None = None
    use_cache: bool = True


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/v1/chat")
def chat(req: ChatRequest) -> dict:
    result = process_request(req.prompt, req.task_hint, req.force_model, req.use_cache)
    return asdict(result)


@app.get("/stats")
def stats() -> dict:
    return stats_snapshot()
