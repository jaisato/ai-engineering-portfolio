"""Evaluación: compara backend frontera (Gemini) vs VLM local sobre un set anotado.

Métricas: json_valid_rate y field_accuracy por campo. El objetivo es demostrar el
trade-off privacidad/coste vs. calidad: ¿cuánta exactitud pierdo al pasar a local?

Estructura esperada de data/eval/labels.jsonl:
  {"image": "data/eval/img_001.png", "gold": {"doc_type": "factura", "total": 1210.0, ...}}
"""
from __future__ import annotations

import json

from src import config
from src.schema import Document

LABELS = config.DATA / "eval" / "labels.jsonl"


def field_accuracy(pred: dict, gold: dict) -> float:
    keys = [k for k in gold if k != "line_items"]
    if not keys:
        return 0.0
    hits = sum(1 for k in keys if str(pred.get(k, "")).strip().lower() == str(gold[k]).strip().lower())
    return hits / len(keys)


def run(backend: str) -> dict:
    if backend not in {"gemini", "local"}:
        raise ValueError("Backend de evaluación desconocido")
    if not LABELS.exists():
        raise SystemExit(f"No existe {LABELS}. Crea un set anotado (ver README).")
    with LABELS.open(encoding="utf-8") as source:
        items = [json.loads(line) for line in source if line.strip()]
    if not items:
        raise ValueError("El conjunto de evaluación está vacío")

    if backend == "gemini":
        from src.extract_gemini import extract_image

        def predict(p):
            return extract_image(p).model_dump()
    else:
        from src.extract_local import extract_image

        def predict(p):
            return Document.model_validate_json(extract_image(p)).model_dump()

    valid, acc = 0, 0.0
    for it in items:
        try:
            pred = predict(it["image"])
            valid += 1
            acc += field_accuracy(pred, it["gold"])
        except Exception:  # noqa: BLE001, S110  # una predicción que falla o no valida cuenta como inválida
            pass
    n = len(items)
    return {"backend": backend, "json_valid_rate": valid / n, "field_accuracy": acc / n, "n": n}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["gemini", "local"], default=config.BACKEND)
    args = ap.parse_args()
    print(json.dumps(run(args.backend), indent=2, ensure_ascii=False))
