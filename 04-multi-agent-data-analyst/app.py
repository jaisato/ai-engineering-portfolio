"""Demo Gradio del analista de datos multi-agente.

Sube un CSV, escribe una pregunta y el agente planifica, escribe código,
lo ejecuta en un sandbox Docker aislado y redacta un informe con las figuras.

Nota: la demo usa el modo de un disparo (sin aprobación humana). El modo
human-in-the-loop está disponible por CLI (python -m src.run --approve).
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import gradio as gr

from src.graph import build_graph

_graph = build_graph(human_approval=False)


def analyze(file_obj, question):
    if file_obj is None:
        return "Sube un CSV primero.", []
    if not question or not question.strip():
        return "Escribe una pregunta.", []

    tmp_dir = Path(tempfile.mkdtemp())
    try:
        tmp = tmp_dir / Path(file_obj.name).name
        shutil.copy(file_obj.name, tmp)
        values = _graph.invoke({"question": question.strip(), "data_path": str(tmp)})
    finally:
        # La copia solo hace falta durante el análisis (las figuras viven en runs/).
        shutil.rmtree(tmp_dir, ignore_errors=True)
    report = values.get("report", "(sin informe)")
    iters = values.get("iterations", 0)
    report = f"{report}\n\n---\n*Iteraciones del agente: {iters}*"
    return report, values.get("figures", [])


with gr.Blocks(title="Analista de datos multi-agente") as demo:
    gr.Markdown(
        "# 📊 Analista de datos multi-agente\n"
        "Sube un CSV y pregunta en lenguaje natural. El agente planifica, "
        "escribe código Python, lo ejecuta en un **sandbox Docker aislado** "
        "(sin red, con límites de CPU/memoria) y se **auto-corrige** si falla."
    )
    with gr.Row():
        with gr.Column():
            f = gr.File(label="CSV", file_types=[".csv"])
            q = gr.Textbox(label="Pregunta", placeholder="¿Qué categoría genera más ingresos?")
            btn = gr.Button("Analizar", variant="primary")
        with gr.Column():
            out = gr.Markdown(label="Informe")
            gallery = gr.Gallery(label="Figuras", columns=2, height="auto")
    btn.click(analyze, inputs=[f, q], outputs=[out, gallery])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
