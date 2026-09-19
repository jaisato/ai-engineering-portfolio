"""Recuperación HÍBRIDA: denso (Qdrant) + disperso (BM25 in-memory) fusionados con RRF.

Por qué híbrido: el denso capta semántica pero falla con términos exactos
(números de artículo, siglas como 'DPO', 'AEPD'); BM25 los capta. RRF combina
ambos rankings sin necesidad de calibrar escalas de score.

Nota de producción: Qdrant soporta vectores dispersos nativos; usar BM25 en
memoria aquí es la versión didáctica y robusta. El upgrade a sparse nativo
está documentado en el README.
"""
from __future__ import annotations

import json

from qdrant_client import QdrantClient

from src import config
from src.embeddings import get_embedder


class HybridRetriever:
    def __init__(self) -> None:
        self.client = QdrantClient(url=config.QDRANT_URL)
        self.embedder = get_embedder()
        self._load_bm25()

    def _load_bm25(self) -> None:
        from rank_bm25 import BM25Okapi

        if not config.CHUNK_STORE.exists():
            raise SystemExit("No existe data/chunks.jsonl. Ejecuta primero la ingesta.")
        self.chunks = [json.loads(line) for line in config.CHUNK_STORE.open(encoding="utf-8")]
        tokenized = [self._tok(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized)

    @staticmethod
    def _tok(text: str) -> list[str]:
        return text.lower().split()

    def _dense(self, query: str, top_k: int) -> list[dict]:
        qvec = self.embedder.embed_query(query)
        res = self.client.query_points(
            collection_name=config.COLLECTION_NAME,
            query=qvec.tolist(),
            limit=top_k,
            with_payload=True,
        )
        return [
            {"id": str(h.id), "text": h.payload["text"], "source": h.payload["source"],
             "article": h.payload.get("article"), "chunk_id": h.payload["chunk_id"]}
            for h in res.points
        ]

    def _sparse(self, query: str, top_k: int) -> list[dict]:
        scores = self.bm25.get_scores(self._tok(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [self.chunks[i] for i in ranked]

    @staticmethod
    def _rrf(rankings: list[list[dict]], k: int) -> list[dict]:
        """Reciprocal Rank Fusion. score(d) = sum 1/(k + rank_en_lista_i(d))."""
        fused: dict[str, dict] = {}
        for ranking in rankings:
            for rank, doc in enumerate(ranking):
                key = doc["id"]
                if key not in fused:
                    fused[key] = {"doc": doc, "score": 0.0}
                fused[key]["score"] += 1.0 / (k + rank + 1)
        ordered = sorted(fused.values(), key=lambda x: x["score"], reverse=True)
        out = []
        for item in ordered:
            d = dict(item["doc"])
            d["rrf_score"] = item["score"]
            out.append(d)
        return out

    def retrieve(self, query: str) -> list[dict]:
        dense = self._dense(query, config.DENSE_TOP_K)
        sparse = self._sparse(query, config.SPARSE_TOP_K)
        return self._rrf([dense, sparse], config.RRF_K)
