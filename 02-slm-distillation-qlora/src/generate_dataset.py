"""Destilación de datos: el TEACHER (modelo frontera) genera pares (factura -> JSON).

Pipeline:
1. El teacher inventa el TEXTO de una factura realista (variedad de formatos/idiomas).
2. El teacher extrae el JSON estructurado de ese texto.
3. Validamos el JSON contra el esquema Pydantic. Lo que no valida, se descarta.
4. Guardamos pares en formato instrucción para el fine-tuning.

Así obtenemos miles de ejemplos etiquetados sin anotación manual. El test set se
genera por separado para evitar fuga de datos (data leakage)."""
from __future__ import annotations

import json
import random

from pydantic import ValidationError

from src import config
from src.schema import Invoice, schema_json

SECTORS = ["consultoría IT", "suministro eléctrico", "material de oficina",
           "servicios logísticos", "catering", "software SaaS", "obra civil"]
COUNTRIES = ["España", "Francia", "Alemania", "Portugal", "Italia"]

GEN_INVOICE_PROMPT = """Genera el TEXTO PLANO de una factura realista y variada del sector
"{sector}" emitida en {country}. Incluye número, fecha, emisor con su identificador fiscal,
cliente, 2-4 líneas de detalle con cantidades y precios, subtotal, impuesto (IVA/VAT) y total.
Varía el formato y el idioma según el país. Devuelve SOLO el texto de la factura."""

EXTRACT_PROMPT = """Extrae los datos de la siguiente FACTURA y devuélvelos como JSON válido
que cumpla EXACTAMENTE este esquema (sin texto adicional, sin markdown):

ESQUEMA:
{schema}

FACTURA:
{invoice_text}

JSON:"""


def _teacher():
    from google import genai

    if not config.GEMINI_API_KEY:
        raise SystemExit("Falta GEMINI_API_KEY en .env.")
    client = genai.Client(api_key=config.GEMINI_API_KEY)

    def gen(prompt: str) -> str:
        r = client.models.generate_content(model=config.TEACHER_MODEL, contents=prompt)
        return (r.text or "").strip()

    return gen


def _clean_json(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
    return text.strip().strip("`").strip()


def build_record(gen) -> dict | None:
    sector = random.choice(SECTORS)
    country = random.choice(COUNTRIES)
    invoice_text = gen(GEN_INVOICE_PROMPT.format(sector=sector, country=country))
    raw = gen(EXTRACT_PROMPT.format(schema=schema_json(), invoice_text=invoice_text))
    try:
        obj = Invoice.model_validate_json(_clean_json(raw))
    except (ValidationError, ValueError):
        return None  # control de calidad: descartamos lo que no valida
    return {
        "instruction": "Extrae los datos de la factura como JSON conforme al esquema.",
        "input": invoice_text,
        "output": obj.model_dump_json(),
    }


def generate(n: int, path) -> int:
    gen = _teacher()
    ok = 0
    with path.open("w", encoding="utf-8") as f:
        attempts = 0
        while ok < n and attempts < n * 3:
            attempts += 1
            rec = build_record(gen)
            if rec is None:
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            ok += 1
            if ok % 20 == 0:
                print(f"  {ok}/{n} ejemplos válidos")
    return ok


def main() -> None:
    config.DATA.mkdir(parents=True, exist_ok=True)
    print(f"Generando {config.N_TRAIN} ejemplos de entrenamiento...")
    n1 = generate(config.N_TRAIN, config.TRAIN_FILE)
    print(f"Generando {config.N_TEST} ejemplos de test (set independiente)...")
    n2 = generate(config.N_TEST, config.TEST_FILE)
    print(f"Listo: train={n1} ({config.TRAIN_FILE}), test={n2} ({config.TEST_FILE})")


if __name__ == "__main__":
    main()
