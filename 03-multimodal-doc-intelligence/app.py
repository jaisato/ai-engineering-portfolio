"""Demo Gradio: sube una imagen de documento o un gráfico y obtén datos estructurados.
El backend (Gemini o VLM local) se elige por env var VLM_BACKEND."""
from __future__ import annotations

import json

import gradio as gr

from src import config


def extract_doc(image_path: str):
    if not image_path:
        return "Sube una imagen."
    if config.BACKEND == "gemini":
        from src.extract_gemini import extract_image

        return extract_image(image_path).model_dump_json(indent=2)
    from src.extract_local import extract_image

    return extract_image(image_path)


def do_chart(image_path: str):
    if not image_path:
        return "Sube un gráfico."
    from src.chart_to_table import chart_to_table

    return chart_to_table(image_path).model_dump_json(indent=2)


with gr.Blocks(title="Inteligencia documental multimodal") as demo:
    gr.Markdown(f"# 📄 Inteligencia documental multimodal\nBackend activo: **{config.BACKEND}**")
    with gr.Tab("Documento → JSON"):
        img1 = gr.Image(type="filepath", label="Documento (factura, recibo, nómina...)")
        b1 = gr.Button("Extraer", variant="primary")
        o1 = gr.Code(language="json")
        b1.click(extract_doc, inputs=img1, outputs=o1)
    with gr.Tab("Gráfico → Tabla"):
        img2 = gr.Image(type="filepath", label="Gráfico")
        b2 = gr.Button("Convertir", variant="primary")
        o2 = gr.Code(language="json")
        b2.click(do_chart, inputs=img2, outputs=o2)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
