import pytest
from fastapi.testclient import TestClient

from src import api, config


class FakeEngine:
    def answer(self, question):
        return {"answer": f"eco: {question}", "sources": [{"source": "rgpd", "article": "5", "rrf_score": 0.5}]}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "_engine", FakeEngine())
    return TestClient(api.app)


def test_ask_is_open_without_api_key(client, monkeypatch):
    monkeypatch.setattr(config, "RAG_API_KEY", "")
    response = client.post("/ask", json={"question": "¿Qué es un dato personal?"})
    assert response.status_code == 200
    assert response.json()["sources"][0]["score"] == 0.5


def test_ask_requires_bearer_when_api_key_is_set(client, monkeypatch):
    monkeypatch.setattr(config, "RAG_API_KEY", "secreto")
    body = {"question": "hola"}
    assert client.post("/ask", json=body).status_code == 401
    assert client.post("/ask", json=body, headers={"Authorization": "Bearer otro"}).status_code == 401
    ok = client.post("/ask", json=body, headers={"Authorization": "Bearer secreto"})
    assert ok.status_code == 200


def test_health_stays_open(client, monkeypatch):
    monkeypatch.setattr(config, "RAG_API_KEY", "secreto")
    assert client.get("/health").status_code == 200


@pytest.mark.parametrize("question", ["", "x" * (config.MAX_QUESTION_CHARS + 1)])
def test_question_length_is_bounded(client, question):
    assert client.post("/ask", json={"question": question}).status_code == 422


def test_engine_failure_is_a_503_without_internal_details(monkeypatch):
    class BrokenEngine:
        def answer(self, question):
            raise ConnectionError("http://qdrant.internal:6333 refused")

    monkeypatch.setattr(config, "RAG_API_KEY", "")
    monkeypatch.setattr(api, "_engine", BrokenEngine())
    response = TestClient(api.app).post("/ask", json={"question": "hola"})
    assert response.status_code == 503
    assert "qdrant.internal" not in response.text


def test_engine_is_built_once_under_concurrent_first_requests(monkeypatch):
    import sys
    import threading
    import time
    import types
    from concurrent.futures import ThreadPoolExecutor

    built = []
    lock = threading.Lock()

    class SlowPipeline:
        def __init__(self):
            time.sleep(0.05)
            with lock:
                built.append(self)

    monkeypatch.setenv("USE_AGENT", "false")
    monkeypatch.setitem(sys.modules, "src.rag", types.SimpleNamespace(RAGPipeline=SlowPipeline))
    monkeypatch.setattr(api, "_engine", None)
    with ThreadPoolExecutor(max_workers=8) as pool:
        engines = list(pool.map(lambda _: api.get_engine(), range(8)))
    assert len(built) == 1
    assert all(e is built[0] for e in engines)
