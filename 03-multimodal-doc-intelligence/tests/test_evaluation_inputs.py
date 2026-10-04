import sys

import pytest

from src import evaluate


@pytest.mark.parametrize("backend", ["gemini", "local"])
@pytest.mark.parametrize("content", ["", "\n  \n"])
def test_empty_evaluation_fails_before_importing_backend(tmp_path, monkeypatch, backend, content):
    path = tmp_path / "empty.jsonl"
    path.write_text(content)
    monkeypatch.setattr(evaluate, "LABELS", path)
    monkeypatch.setitem(sys.modules, "src.extract_gemini", None)
    monkeypatch.setitem(sys.modules, "src.extract_local", None)
    with pytest.raises(ValueError, match="vacío"):
        evaluate.run(backend)


def test_unknown_backend_fails_without_loading_model():
    with pytest.raises(ValueError, match="desconocido"):
        evaluate.run("typo")
