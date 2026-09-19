"""Chunking estructural orientado a textos legales (artículos del RGPD).

Estrategia:
1. Detectar fronteras de 'Artículo N' por regex.
2. Si un artículo es más largo que CHUNK_SIZE, partirlo por párrafos con solapamiento.
3. Conservar metadatos (artículo, fuente) para citar con precisión.
"""
from __future__ import annotations

import re

from src import config

ARTICLE_RE = re.compile(
    r"(?im)^\s*(art[íi]culo|article)\s+(\d+[a-z]?)\b.*$"
)


def _split_long(text: str, size: int, overlap: int) -> list[str]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("size must be positive and overlap must be in [0, size)")
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start : start + size])
        start += max(1, size - overlap)
    return chunks


def split_by_articles(text: str) -> list[dict]:
    """Devuelve lista de {text, article} respetando fronteras de artículo."""
    matches = list(ARTICLE_RE.finditer(text))
    segments: list[dict] = []

    if not matches:
        # Sin estructura detectable: fallback a corte por tamaño.
        for piece in _split_long(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP):
            segments.append({"text": piece.strip(), "article": None})
        return [s for s in segments if s["text"]]

    preamble = text[:matches[0].start()].strip()
    for piece in _split_long(preamble, config.CHUNK_SIZE, config.CHUNK_OVERLAP):
        segments.append({"text": piece.strip(), "article": None})

    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        article_no = m.group(2)
        body = text[start:end].strip()
        if len(body) <= config.CHUNK_SIZE:
            segments.append({"text": body, "article": article_no})
        else:
            for piece in _split_long(body, config.CHUNK_SIZE, config.CHUNK_OVERLAP):
                segments.append({"text": piece.strip(), "article": article_no})
    return [s for s in segments if s["text"]]
