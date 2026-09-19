"""Demo Gradio (entrypoint para Hugging Face Spaces).
Para HF Spaces: este app.py + requirements.txt + README con frontmatter (sdk: gradio).
Asume que el índice ya está construido y Qdrant accesible (ver deploy/cloud_run.md)."""
from __future__ import annotations

import gradio as gr

_engine = None


def get_engine():
    global _engine
    if _engine is None:
        from src.graph import AgenticRAG

        _engine = AgenticRAG()
    return _engine


def respond(question: str):
    if not question.strip():
        return "Escribe una pregunta sobre el RGPD.", ""
    res = get_engine().answer(question)
    sources = "\n".join(
        f"- [{s['source']}" + (f" · art. {s['article']}" if s.get("article") else "") + "]"
        for s in res["sources"]
    )
    return res["answer"], sources


with gr.Blocks(title="Asistente RGPD (RAG agéntico)") as demo:
    gr.Markdown("# ⚖️ Asistente RGPD — RAG agéntico\nRecuperación híbrida + reranking + auto-corrección (LangGraph).")
    inp = gr.Textbox(label="Tu pregunta", placeholder="¿Qué derechos tiene el interesado sobre sus datos?")
    btn = gr.Button("Preguntar", variant="primary")
    out = gr.Markdown(label="Respuesta")
    src = gr.Textbox(label="Fuentes citadas", interactive=False)
    btn.click(respond, inputs=inp, outputs=[out, src])
    inp.submit(respond, inputs=inp, outputs=[out, src])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
