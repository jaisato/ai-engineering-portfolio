"""Evaluación de regresión (LLM-as-judge).

Por qué importa: en LLMs no hay 'tests verdes' clásicos. La forma profesional de
evitar que un cambio (de prompt, de modelo, de routing) degrade la calidad es una
PUERTA DE CALIDAD: pasamos un conjunto dorado de prompts por el gateway, un modelo
juez puntúa cada respuesta contra su rúbrica, y si la media cae por debajo de un
umbral, el proceso FALLA (código de salida 1). No se ejecuta en CI: hace llamadas
reales a Gemini y la nota del juez no es determinista, así que se lanza a mano.

Uso:
    GEMINI_API_KEY=... python -m eval.ci_eval
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from src.gateway import process_request

GOLDEN = Path(__file__).parent / "golden_set.jsonl"
THRESHOLD = float(os.getenv("EVAL_THRESHOLD", "3.5"))   # media mínima (1-5)
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemini-2.5-flash")

JUDGE_PROMPT = """Eres un evaluador estricto. Puntúa de 1 a 5 la RESPUESTA según si \
cumple la RÚBRICA para la PREGUNTA dada. Devuelve SOLO un JSON válido, sin markdown, \
con las claves "score" (entero 1-5) y "reason" (frase breve).

PREGUNTA:
{prompt}

RÚBRICA:
{rubric}

RESPUESTA A EVALUAR:
{answer}

JSON:"""


def _judge(prompt: str, rubric: str, answer: str) -> tuple[int, str]:
    from google import genai

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    r = client.models.generate_content(
        model=JUDGE_MODEL,
        contents=JUDGE_PROMPT.format(prompt=prompt, rubric=rubric, answer=answer),
    )
    txt = (r.text or "").strip().replace("```json", "").replace("```", "").strip()
    try:
        data = json.loads(txt)
        return int(data["score"]), str(data.get("reason", ""))
    except Exception:  # noqa: BLE001  # una respuesta del juez que no se puede interpretar puntúa 1
        return 1, f"juez ilegible: {txt[:120]}"


def main() -> None:
    if not os.getenv("GEMINI_API_KEY"):
        raise SystemExit("Falta GEMINI_API_KEY para la evaluación.")

    cases = [json.loads(l) for l in GOLDEN.read_text("utf-8").splitlines() if l.strip()]
    scores: list[int] = []

    print(f"{'ID':<22} {'MODELO':<22} {'PUNT':<5} MOTIVO")
    print("-" * 90)
    for c in cases:
        # Cache OFF: queremos evaluar de verdad el modelo enrutado, no la caché.
        result = process_request(c["prompt"], c.get("task_hint"), use_cache=False)
        score, reason = _judge(c["prompt"], c["rubric"], result.response)
        scores.append(score)
        print(f"{c['id']:<22} {result.model:<22} {score:<5} {reason[:50]}")

    mean = sum(scores) / len(scores)
    print("-" * 90)
    print(f"Media: {mean:.2f}/5   Umbral: {THRESHOLD}")

    if mean < THRESHOLD:
        print(f"\n❌ FALLO: la calidad media ({mean:.2f}) está por debajo del umbral ({THRESHOLD}).")
        sys.exit(1)
    print(f"\n✅ OK: la calidad media ({mean:.2f}) cumple el umbral ({THRESHOLD}).")


if __name__ == "__main__":
    main()
