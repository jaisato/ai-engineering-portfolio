"""Extracción multimodal vía Gemini (modelo frontera). Camino de máxima calidad/cero setup.
Acepta imágenes o PDFs; aquí mostramos imagen (PNG/JPG)."""
from __future__ import annotations

from pathlib import Path

from src import config
from src.schema import Document, document_schema_json

PROMPT = """Analiza el DOCUMENTO de la imagen y extrae sus datos como JSON válido conforme
a este esquema (sin markdown ni texto adicional):

{schema}

Si un campo no aparece, usa null. Devuelve SOLO el JSON."""


def _clean(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
    return text.strip().strip("`").strip()


def extract_image(image_path: str | Path) -> Document:
    from google import genai
    from google.genai import types

    if not config.GEMINI_API_KEY:
        raise SystemExit("Falta GEMINI_API_KEY en .env.")
    client = genai.Client(api_key=config.GEMINI_API_KEY)

    image_bytes = Path(image_path).read_bytes()
    suffix = Path(image_path).suffix.lower().lstrip(".")
    mime = "image/png" if suffix == "png" else "image/jpeg"

    resp = client.models.generate_content(
        model=config.GEMINI_MODEL,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime),
            PROMPT.format(schema=document_schema_json()),
        ],
    )
    return Document.model_validate_json(_clean(resp.text or ""))


if __name__ == "__main__":
    import sys

    doc = extract_image(sys.argv[1])
    print(doc.model_dump_json(indent=2))
