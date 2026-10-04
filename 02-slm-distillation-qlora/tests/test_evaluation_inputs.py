import sys

import pytest

from src import evaluate


@pytest.mark.parametrize("content", ["", "\n  \n"])
def test_empty_evaluation_fails_before_importing_model(tmp_path, monkeypatch, content):
    path = tmp_path / "empty.jsonl"
    path.write_text(content)
    monkeypatch.setattr(evaluate.config, "TEST_FILE", path)
    monkeypatch.setitem(sys.modules, "src.infer", None)
    with pytest.raises(ValueError, match="vacío"):
        evaluate.evaluate_student()


def test_load_test_ignores_blank_lines(tmp_path, monkeypatch):
    path = tmp_path / "test.jsonl"
    path.write_text('\n{"input": "x", "output": "{}"}\n\n')
    monkeypatch.setattr(evaluate.config, "TEST_FILE", path)
    assert evaluate.load_test() == [{"input": "x", "output": "{}"}]
