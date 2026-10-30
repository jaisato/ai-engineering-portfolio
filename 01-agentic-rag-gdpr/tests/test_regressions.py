import pytest

from src import config
from src.chunking import _split_long, split_by_articles


def test_preamble_is_preserved(monkeypatch):
    monkeypatch.setattr(config, "CHUNK_SIZE", 1000)
    monkeypatch.setattr(config, "CHUNK_OVERLAP", 20)
    chunks = split_by_articles("Considerando la protección de datos.\nArtículo 1 Objeto\nReglas.")
    assert chunks[0] == {"text": "Considerando la protección de datos.", "article": None}
    assert chunks[1]["article"] == "1"

@pytest.mark.parametrize("size,overlap", [(0,0), (-1,0), (3,-1), (3,3)])
def test_invalid_chunk_bounds(size, overlap):
    with pytest.raises(ValueError):
        _split_long("sample", size, overlap)


def test_build_index_aborts_before_touching_qdrant_when_raw_dir_is_empty(monkeypatch):
    from src import ingest

    called = False

    def fake_qdrant(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("QdrantClient should not be called when there are no documents")

    monkeypatch.setattr(ingest, "load_documents", list)
    monkeypatch.setattr(ingest, "QdrantClient", fake_qdrant)
    with pytest.raises(SystemExit):
        ingest.build_index()
    assert called is False


def test_build_index_keeps_previous_collection_when_embeddings_fail(monkeypatch):
    from src import ingest

    class FakeClient:
        def __init__(self, *args, **kwargs):
            self.deleted = False

        def collection_exists(self, name):
            return True

        def delete_collection(self, name):
            self.deleted = True

        def create_collection(self, **kwargs):
            raise AssertionError("no se recrea la colección si no hay vectores")

        def upsert(self, **kwargs):
            raise AssertionError("no se escribe nada si no hay vectores")

    class FailingEmbedder:
        def embed_passages(self, texts):
            raise RuntimeError("CUDA out of memory")

    clients = []

    def fake_qdrant(*args, **kwargs):
        clients.append(FakeClient())
        return clients[-1]

    monkeypatch.setattr(ingest, "load_documents", lambda: [{"source": "a.txt", "text": "Artículo 1. texto"}])
    monkeypatch.setattr(ingest, "get_embedder", lambda: FailingEmbedder())
    monkeypatch.setattr(ingest, "QdrantClient", fake_qdrant)
    with pytest.raises(RuntimeError, match="CUDA"):
        ingest.build_index()
    assert clients and clients[0].deleted is False
