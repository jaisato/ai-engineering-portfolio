"""Demo Gradio (app.py): las mismas protecciones que la API /ask."""
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("gradio")

import app  # tras el importorskip: sin gradio no hay demo que probar
from src import config


class RecordingEngine:
    def __init__(self):
        self.questions = []

    def answer(self, question):
        self.questions.append(question)
        return {"answer": "ok", "sources": [{"source": "rgpd", "article": "33"}]}


def test_question_over_the_api_limit_never_reaches_the_engine(monkeypatch):
    engine = RecordingEngine()
    monkeypatch.setattr(app, "_engine", engine)
    answer, sources = app.respond("x" * (config.MAX_QUESTION_CHARS + 1))
    assert str(config.MAX_QUESTION_CHARS) in answer
    assert sources == ""
    assert engine.questions == []


def test_question_is_stripped_and_answered(monkeypatch):
    engine = RecordingEngine()
    monkeypatch.setattr(app, "_engine", engine)
    answer, sources = app.respond("  ¿Plazo de notificación?  ")
    assert engine.questions == ["¿Plazo de notificación?"]
    assert answer == "ok"
    assert sources == "- [rgpd · art. 33]"
    assert app.respond("   ") == ("Escribe una pregunta sobre el RGPD.", "")


def test_engine_is_built_once_under_concurrent_first_questions(monkeypatch):
    built = []
    lock = threading.Lock()

    class SlowAgent:
        def __init__(self):
            time.sleep(0.05)
            with lock:
                built.append(self)

    monkeypatch.setitem(sys.modules, "src.graph", types.SimpleNamespace(AgenticRAG=SlowAgent))
    monkeypatch.setattr(app, "_engine", None)
    with ThreadPoolExecutor(max_workers=8) as pool:
        engines = list(pool.map(lambda _: app.get_engine(), range(8)))
    assert len(built) == 1
    assert all(e is built[0] for e in engines)
