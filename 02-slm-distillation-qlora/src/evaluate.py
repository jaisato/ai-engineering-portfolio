"""Evaluación comparativa: base vs student (vs teacher).

Métricas:
  - json_valid_rate: % de salidas que son JSON válido conforme al esquema.
  - field_accuracy: exactitud media por campo (coincidencia exacta normalizada).
  - latencia y coste (orientativo) para justificar el caso de negocio del SLM.

El argumento del proyecto: un SLM especializado puede igualar al teacher en esta
tarea concreta a una fracción del coste y latencia, y corriendo en local/privado."""
from __future__ import annotations

import json
import time

from src import config
from src.schema import Invoice


def load_test() -> list[dict]:
    with config.TEST_FILE.open(encoding="utf-8") as source:
        items = [json.loads(line) for line in source if line.strip()]
    if not items:
        raise ValueError("El conjunto de evaluación está vacío")
    return items


def field_accuracy(pred: dict, gold: dict) -> float:
    keys = [k for k in gold if k != "line_items"]
    hits = sum(1 for k in keys if str(pred.get(k, "")).strip().lower() == str(gold[k]).strip().lower())
    return hits / max(1, len(keys))


def evaluate_student() -> dict:
    test = load_test()
    from src.infer import extract, load_model

    model, tokenizer = load_model()
    valid, acc_sum, t0 = 0, 0.0, time.time()
    for ex in test:
        raw = extract(model, tokenizer, ex["input"])
        try:
            pred = Invoice.model_validate_json(raw).model_dump()
            valid += 1
            acc_sum += field_accuracy(pred, json.loads(ex["output"]))
        except Exception:  # noqa: BLE001, S110  # una predicción que no se puede validar o puntuar cuenta como inválida
            pass
    dt = time.time() - t0
    n = len(test)
    return {"model": "student", "json_valid_rate": valid / n,
            "field_accuracy": acc_sum / n, "avg_latency_s": dt / n}


def main() -> None:
    res = evaluate_student()
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print("\nCompleta esta tabla en tu README con base/student/teacher:")
    print("| modelo | json_valid | field_acc | latencia | coste/1k |")


if __name__ == "__main__":
    main()
