"""Chart-to-table: convierte un gráfico (imagen) en una tabla estructurada.

Tarea multimodal de alto valor: digitalizar datos atrapados en gráficos de
informes/PDF. Usa el backend configurado (Gemini o VLM local)."""
from __future__ import annotations

from pathlib import Path

from src import config
from src.schema import TableExtraction

PROMPT = """Observa el GRÁFICO de la imagen y reconstruye los datos subyacentes como tabla.
Devuelve JSON válido con esta forma exacta (sin markdown):
{"columns": ["...", "..."], "rows": [["...","..."], ...], "notes": "..."}
Incluye en 'notes' el tipo de gráfico y unidades si son visibles. Devuelve SOLO el JSON."""


def _clean(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
    return text.strip().strip("`").strip()


def chart_to_table(image_path: str | Path) -> TableExtraction:
    if config.BACKEND == "gemini":
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=config.GEMINI_API_KEY)
        data = Path(image_path).read_bytes()
        mime = "image/png" if str(image_path).lower().endswith("png") else "image/jpeg"
        resp = client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=[types.Part.from_bytes(data=data, mime_type=mime), PROMPT],
        )
        raw = resp.text or ""
    else:
        from PIL import Image

        from src.extract_local import _load

        model, processor = _load()
        image = Image.open(image_path).convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(images=image, text=prompt, return_tensors="pt").to(model.device)
        out = model.generate(**inputs, max_new_tokens=config.MAX_NEW_TOKENS, do_sample=False)
        raw = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]

    return TableExtraction.model_validate_json(_clean(raw))


if __name__ == "__main__":
    import sys

    print(chart_to_table(sys.argv[1]).model_dump_json(indent=2))
