"""Ingesta: carga documentos, chunking estructural, embeddings densos -> Qdrant.
Además persiste los chunks en JSONL para reconstruir el índice BM25 (recuperación dispersa)."""
from __future__ import annotations

import json
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src import config
from src.chunking import split_by_articles
from src.embeddings import get_embedder


def load_documents(folder=config.DATA_RAW) -> list[dict]:
    docs = []
    for path in sorted(folder.glob("**/*")):
        if path.suffix.lower() in {".txt", ".md"}:
            docs.append(
                {"source": path.name, "text": path.read_text(encoding="utf-8", errors="ignore")}
            )
    return docs


def build_index() -> None:
    docs = load_documents()
    if not docs:
        raise SystemExit(
            "No hay documentos en data/raw/. Ejecuta antes: python -m scripts.download_gdpr"
        )

    embedder = get_embedder()
    client = QdrantClient(url=config.QDRANT_URL)

    points: list[PointStruct] = []
    chunk_records: list[dict] = []

    for doc in docs:
        segments = split_by_articles(doc["text"])
        texts = [s["text"] for s in segments]
        vectors = embedder.embed_passages(texts)
        for i, (seg, vec) in enumerate(zip(segments, vectors)):
            cid = str(uuid.uuid4())
            payload = {
                "text": seg["text"],
                "source": doc["source"],
                "article": seg["article"],
                "chunk_id": i,
            }
            points.append(PointStruct(id=cid, vector=vec.tolist(), payload=payload))
            chunk_records.append({"id": cid, **payload})

    # La colección anterior solo se sustituye cuando ya hay vectores con los que
    # hacerlo: un fallo de embeddings (OOM, CUDA) a mitad dejaba el índice borrado.
    if client.collection_exists(config.COLLECTION_NAME):
        client.delete_collection(config.COLLECTION_NAME)
    client.create_collection(
        collection_name=config.COLLECTION_NAME,
        vectors_config=VectorParams(size=config.EMBED_DIM, distance=Distance.COSINE),
    )
    client.upsert(collection_name=config.COLLECTION_NAME, points=points)

    config.CHUNK_STORE.parent.mkdir(parents=True, exist_ok=True)
    with config.CHUNK_STORE.open("w", encoding="utf-8") as f:
        for rec in chunk_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Indexados {len(points)} chunks de {len(docs)} documento(s).")
    print(f"Chunks persistidos en {config.CHUNK_STORE} (para BM25).")


if __name__ == "__main__":
    build_index()
