"""API REST con FastAPI. Expone el RAG (simple o agéntico) como servicio."""
from __future__ import annotations

import logging
import os
import secrets
import threading

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from src import config

app = FastAPI(title="GDPR Agentic RAG", version="1.0.0")
_log = logging.getLogger("gdpr_rag")
if not config.RAG_API_KEY:
    _log.warning("RAG_API_KEY no definido: /ask queda abierto (solo para uso local).")

_engine = None
_engine_lock = threading.Lock()


def get_engine():
    """Motor único por proceso, creado en la primera petición.

    FastAPI atiende los endpoints síncronos en un pool de hilos: sin lock, las
    peticiones que llegaban juntas al arrancar construían cada una su motor
    (BGE-M3 + reranker + cliente Qdrant), multiplicando la memoria de GPU hasta
    el OOM. Doble comprobación para no pagar el lock una vez creado.
    """
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                if os.getenv("USE_AGENT", "true").lower() == "true":
                    from src.graph import AgenticRAG

                    _engine = AgenticRAG()
                else:
                    from src.rag import RAGPipeline

                    _engine = RAGPipeline()
    return _engine


def require_api_key(authorization: str | None = Header(default=None)) -> None:
    expected = config.RAG_API_KEY
    if not expected:
        return
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not secrets.compare_digest(token.encode(), expected.encode()):
        raise HTTPException(401, "API key inválida o ausente", headers={"WWW-Authenticate": "Bearer"})


class Query(BaseModel):
    # Sin tope, una sola petición mandaba al LLM (y al reranker) un texto de
    # cualquier tamaño, varias veces en el modo agéntico.
    question: str = Field(min_length=1, max_length=config.MAX_QUESTION_CHARS)


class Source(BaseModel):
    source: str
    article: str | None = None
    score: float | None = None


class Answer(BaseModel):
    answer: str
    sources: list[Source]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=Answer, dependencies=[Depends(require_api_key)])
def ask(query: Query) -> Answer:
    try:
        res = get_engine().answer(query.question)
    except Exception as exc:
        # Qdrant caído, cuota del LLM agotada, modelo que no carga: para el
        # cliente es una dependencia no disponible (503), no un 500 genérico, y
        # sin el mensaje interno (URLs, rutas, cuerpos de error del proveedor).
        _log.warning("Fallo del motor RAG: %s", type(exc).__name__, exc_info=True)
        raise HTTPException(503, "Servicio RAG no disponible; reintenta más tarde") from exc
    sources = [
        Source(
            source=s["source"],
            article=s.get("article"),
            score=s.get("rerank_score", s.get("rrf_score")),
        )
        for s in res["sources"]
    ]
    return Answer(answer=res["answer"], sources=sources)
