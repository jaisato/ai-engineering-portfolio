"""Inferencia con el student fine-tuneado (adaptadores LoRA sobre el base 4-bit)."""
from __future__ import annotations

from src import config
from src.schema import Invoice


def load_model():
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(config.OUTPUT_DIR),  # carga base + adaptadores
        max_seq_length=config.MAX_SEQ_LEN,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    return model, tokenizer


def extract(model, tokenizer, invoice_text: str) -> str:
    messages = [{"role": "user",
                 "content": f"Extrae los datos de la factura como JSON conforme al esquema.\n\nFACTURA:\n{invoice_text}"}]
    inputs = tokenizer.apply_chat_template(messages, tokenize=True,
                                           add_generation_prompt=True, return_tensors="pt").to("cuda")
    out = model.generate(input_ids=inputs, max_new_tokens=512, temperature=0.0, do_sample=False)
    text = tokenizer.decode(out[0][inputs.shape[1]:], skip_special_tokens=True)
    return text.strip()


if __name__ == "__main__":
    import sys

    model, tokenizer = load_model()
    sample = sys.stdin.read() or "Factura Nº A-2026/014 ... Total 1210,00 EUR"
    raw = extract(model, tokenizer, sample)
    print(raw)
    try:
        print("\n[válido]", Invoice.model_validate_json(raw).model_dump())
    except Exception as e:  # noqa: BLE001  # CLI de prueba: informa de cualquier salida inválida
        print("\n[inválido]", e)
