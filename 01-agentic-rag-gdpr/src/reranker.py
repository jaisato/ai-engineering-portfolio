"""Reranking con cross-encoder (BGE reranker v2-m3).

El recuperador híbrido prioriza recall (traer muchos candidatos); el reranker
prioriza precision (ordenar finamente los mejores). Es la optimización barata
que más sube la calidad del contexto que llega al LLM.
"""
from __future__ import annotations

from functools import lru_cache

from src import config


class Reranker:
    def __init__(self) -> None:
        from FlagEmbedding import FlagReranker

        self.model = FlagReranker(config.RERANKER_MODEL, use_fp16=True)

    def rerank(self, query: str, docs: list[dict], top_n: int = config.RERANK_TOP_N) -> list[dict]:
        if not docs:
            return []
        pairs = [[query, d["text"]] for d in docs]
        scores = self.model.compute_score(pairs, normalize=True)
        if not isinstance(scores, list):
            scores = [scores]
        for d, s in zip(docs, scores):
            d["rerank_score"] = float(s)
        return sorted(docs, key=lambda d: d["rerank_score"], reverse=True)[:top_n]


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    return Reranker()
