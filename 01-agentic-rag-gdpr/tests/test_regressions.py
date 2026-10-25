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
