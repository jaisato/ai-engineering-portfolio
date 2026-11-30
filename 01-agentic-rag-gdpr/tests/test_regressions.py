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


def test_agentic_models_are_loaded_once_under_concurrent_first_requests(monkeypatch):
    """El motor agéntico carga BGE-M3, reranker y LLM en el primer nodo: con varias
    peticiones a la vez, cada una cargaba los suyos (OOM de GPU)."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from src import graph

    built: dict[str, int] = {"retriever": 0, "reranker": 0, "llm": 0}
    lock = threading.Lock()

    def slow(kind):
        def factory():
            time.sleep(0.05)
            with lock:
                built[kind] += 1
            return object()

        return factory

    monkeypatch.setattr(graph, "HybridRetriever", slow("retriever"))
    monkeypatch.setattr(graph, "get_reranker", slow("reranker"))
    monkeypatch.setattr(graph, "get_llm", slow("llm"))
    monkeypatch.setattr(graph, "_retriever", None)
    monkeypatch.setattr(graph, "_reranker", None)
    monkeypatch.setattr(graph, "_llm", None)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: graph._lazy(), range(8)))
    assert built == {"retriever": 1, "reranker": 1, "llm": 1}
    assert all(r == results[0] for r in results)
    assert all(part is not None for part in results[0])


class _FakeLLM:
    """Responde a cada prompt del grafo según su plantilla."""

    def __init__(self, grades):
        self.grades = list(grades)

    def generate(self, prompt):
        if prompt.startswith("Descompón"):
            return "- ¿Cuál es el plazo de notificación?\n- ¿A quién se notifica?"
        if prompt.startswith("Evalúa"):
            return self.grades.pop(0)
        if prompt.startswith("La búsqueda anterior"):
            return "notificación brecha autoridad de control 72 horas"
        return "respuesta"


class _FakeRetriever:
    def __init__(self):
        self.queries = []

    def retrieve(self, query):
        self.queries.append(query)
        return [{"id": query, "text": query, "source": "rgpd", "article": "33"}]


class _FakeReranker:
    def rerank(self, question, docs, top_n):
        return docs[:top_n]


def _agent(monkeypatch, grades):
    from src import graph

    retriever, reranker, llm = _FakeRetriever(), _FakeReranker(), _FakeLLM(grades)
    monkeypatch.setattr(graph, "_lazy", lambda: (retriever, reranker, llm))
    return graph.AgenticRAG(), retriever


def test_first_retrieval_uses_the_decomposed_sub_queries(monkeypatch):
    """`retrieve` descartaba las subpreguntas si el LLM no repetía la pregunta literal."""
    agent, retriever = _agent(monkeypatch, ["SUFICIENTE"])
    agent.answer("¿Cuál es el plazo para notificar una violación de seguridad y a quién?")
    assert retriever.queries == ["¿Cuál es el plazo de notificación?", "¿A quién se notifica?"]


def test_decompose_caps_the_number_of_sub_queries(monkeypatch):
    from src import graph

    class Verbose(_FakeLLM):
        def generate(self, prompt):
            if prompt.startswith("Descompón"):
                return "\n".join(f"sub {i}" for i in range(10))
            return super().generate(prompt)

    retriever, reranker, llm = _FakeRetriever(), _FakeReranker(), Verbose(["SUFICIENTE"])
    monkeypatch.setattr(graph, "_lazy", lambda: (retriever, reranker, llm))
    graph.AgenticRAG().answer("pregunta")
    assert retriever.queries == ["sub 0", "sub 1", "sub 2"]


def test_refined_query_replaces_sub_queries_after_refine(monkeypatch):
    """Con «INSUFICIENTE» el agente reformula y vuelve a buscar con la consulta nueva.

    Antes «INSUFICIENTE» contaba como suficiente (contiene «SUFICIENTE») y el
    bucle de refinamiento no se ejecutaba nunca.
    """
    agent, retriever = _agent(monkeypatch, ["INSUFICIENTE", "SUFICIENTE"])
    res = agent.answer("¿Plazo de notificación de una brecha?")
    assert res["attempts"] == 1
    assert retriever.queries[-1] == "notificación brecha autoridad de control 72 horas"
    assert len(retriever.queries) == 3  # dos subpreguntas + la consulta refinada


@pytest.mark.parametrize(
    ("verdict", "expected"),
    [
        ("SUFICIENTE", True),
        ("Suficiente.", True),
        ("**SUFICIENTE**", True),
        ("INSUFICIENTE", False),
        ("insuficiente: faltan los plazos", False),
        ("El contexto es INSUFICIENTE", False),
        ("No lo sé", False),
        ("", False),
        # El caso contrario: «suficiente» dentro de una frase que lo niega, o antes
        # del veredicto real. Ante la duda, insuficiente (cuesta una reformulación).
        ("No es suficiente", False),
        ("NO SUFICIENTE", False),
        ("El contexto no resulta suficiente para responder con rigor", False),
        ("No hay contexto suficiente", False),
        ("Sería suficiente si citara el artículo 33, pero no lo cita: INSUFICIENTE", False),
        ("SUFICIENTE o INSUFICIENTE: INSUFICIENTE", False),
        ("in-suficiente", False),
        ("Es autosuficiente", False),
        ("El contexto es suficiente; no falta nada", True),
        ("No cabe duda de que el contexto es suficiente", True),
        ("Los fragmentos son suficientes", True),
        ("_SUFICIENTE_", True),
    ],
)
def test_grade_verdict_parsing(verdict, expected):
    from src.graph import is_sufficient

    assert is_sufficient(verdict) is expected
