"""Wrapper de BGE-M3. Genera vectores densos en fp16 para ahorrar VRAM (~2.3 GB)."""
from __future__ import annotations

from functools import lru_cache

from src import config


class Embedder:
    def __init__(self) -> None:
        from FlagEmbedding import BGEM3FlagModel

        # use_fp16=True: media precisión, mitad de VRAM, sin pérdida apreciable de calidad.
        self.model = BGEM3FlagModel(config.EMBED_MODEL, use_fp16=True)

    def embed_passages(self, texts: list[str], batch_size: int = 12):
        out = self.model.encode(
            texts,
            batch_size=batch_size,
            max_length=1024,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        return out["dense_vecs"]

    def embed_query(self, text: str):
        out = self.model.encode([text], return_dense=True)
        return out["dense_vecs"][0]


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """Singleton: el modelo se carga una sola vez por proceso."""
    return Embedder()
