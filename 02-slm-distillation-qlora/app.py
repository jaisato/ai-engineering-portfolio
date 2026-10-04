"""Demo Gradio: pega el texto de una factura y obtén el JSON estructurado del SLM.
Para HF Spaces conviene servir el GGUF vía un backend ligero o usar Inference Endpoints
(ver deploy/). Esta demo asume el modelo accesible localmente con Unsloth + GPU."""
from __future__ import annotations

import json

import gradio as gr

_model = None
_tok = None


def _ensure():
    global _model, _tok
    if _model is None:
        from src.infer import load_model

        _model, _tok = load_model()
    return _model, _tok


def run(invoice_text: str):
    if not invoice_text.strip():
        return "Pega el texto de una factura."
    from src.infer import extract
    from src.schema import Invoice

    model, tok = _ensure()
    raw = extract(model, tok, invoice_text)
    try:
        obj = Invoice.model_validate_json(raw)
        return json.dumps(obj.model_dump(), indent=2, ensure_ascii=False)
    except Exception:  # noqa: BLE001  # demo: cualquier salida que no valide se devuelve cruda
        return raw  # devuelve crudo si no valida (útil para depurar)


with gr.Blocks(title="Extractor de facturas (SLM)") as demo:
    gr.Markdown("# 🧾 Extractor de facturas — SLM destilado (QLoRA)\nTexto de factura → JSON estructurado.")
    inp = gr.Textbox(label="Texto de la factura", lines=12)
    btn = gr.Button("Extraer", variant="primary")
    out = gr.Code(label="JSON extraído", language="json")
    btn.click(run, inputs=inp, outputs=out)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
