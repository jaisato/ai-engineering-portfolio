"""API REST con FastAPI. Expone el RAG (simple o agéntico) como servicio."""
from __future__ import annotations

import os

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="GDPR Agentic RAG", version="1.0.0")

_engine = None


def get_engine():
    global _engine
    if _engine is None:
        if os.getenv("USE_AGENT", "true").lower() == "true":
            from src.graph import AgenticRAG

            _engine = AgenticRAG()
        else:
            from src.rag import RAGPipeline

            _engine = RAGPipeline()
    return _engine


class Query(BaseModel):
    question: str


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


@app.post("/ask", response_model=Answer)
def ask(query: Query) -> Answer:
    res = get_engine().answer(query.question)
    sources = [
        Source(
            source=s["source"],
            article=s.get("article"),
            score=s.get("rerank_score", s.get("rrf_score")),
        )
        for s in res["sources"]
    ]
    return Answer(answer=res["answer"], sources=sources)
