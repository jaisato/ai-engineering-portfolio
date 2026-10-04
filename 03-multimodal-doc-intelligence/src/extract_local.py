"""Extracción multimodal con un VLM LOCAL (privado, coste 0).

Argumento del proyecto: para muchos documentos, un VLM de 3-4B en 4-bit es
"suficientemente bueno" y mantiene los datos dentro de tu infraestructura
(crítico en sanidad, legal, finanzas). Cabe en los 8 GB de la RTX 4070."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from src import config
from src.schema import Document, document_schema_json

PROMPT = """Extrae los datos del documento de la imagen como JSON conforme a este esquema
(sin markdown). Usa null donde falte información:

{schema}

JSON:"""


@lru_cache(maxsize=1)
def _load():
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    kwargs = {"torch_dtype": torch.float16, "device_map": "auto"}
    if config.LOAD_IN_4BIT:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16
        )
    model = AutoModelForImageTextToText.from_pretrained(config.LOCAL_VLM, **kwargs)
    processor = AutoProcessor.from_pretrained(config.LOCAL_VLM)
    return model, processor


def _clean(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        text = text.removeprefix("json")
    return text.strip().strip("`").strip()


def extract_image(image_path: str | Path) -> str:
    from PIL import Image

    model, processor = _load()
    image = Image.open(image_path).convert("RGB")
    messages = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": PROMPT.format(schema=document_schema_json())},
    ]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=config.MAX_NEW_TOKENS, do_sample=False)
    text = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                  skip_special_tokens=True)[0]
    return _clean(text)


if __name__ == "__main__":
    import sys

    raw = extract_image(sys.argv[1])
    print(raw)
    try:
        print("\n[válido]", Document.model_validate_json(raw).model_dump())
    except Exception as e:  # noqa: BLE001  # CLI de prueba: informa de cualquier salida inválida
        print("\n[inválido]", e)
