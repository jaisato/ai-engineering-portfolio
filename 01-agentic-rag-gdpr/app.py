"""Demo Gradio (entrypoint para Hugging Face Spaces).
Para HF Spaces: este app.py + requirements.txt + README con frontmatter (sdk: gradio).
Asume que el índice ya está construido y Qdrant accesible (ver deploy/cloud_run.md)."""
from __future__ import annotations

import threading

import gradio as gr

from src import config

_engine = None
_engine_lock = threading.Lock()


def get_engine():
    """Motor único por proceso, como `src.api.get_engine`.

    Gradio atiende cada evento en su propio hilo (el clic y el Enter son dos
    eventos distintos): sin candado, dos primeras preguntas a la vez construían
    dos motores. Doble comprobación para no pagar el candado una vez creado.
    """
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                from src.graph import AgenticRAG

                _engine = AgenticRAG()
    return _engine


def respond(question: str):
    question = (question or "").strip()
    if not question:
        return "Escribe una pregunta sobre el RGPD.", ""
    # El mismo tope que /ask (MAX_QUESTION_CHARS): esta demo es la entrada pública
    # (HF Spaces) y cada pregunta del modo agéntico son varias llamadas al LLM con
    # tu cuota, más el reranker, sobre un texto que nadie acotaba.
    if len(question) > config.MAX_QUESTION_CHARS:
        return (
            f"La pregunta supera el máximo de {config.MAX_QUESTION_CHARS} caracteres; acórtala.",
            "",
        )
    res = get_engine().answer(question)
    sources = "\n".join(
        f"- [{s['source']}" + (f" · art. {s['article']}" if s.get("article") else "") + "]"
        for s in res["sources"]
    )
    return res["answer"], sources


with gr.Blocks(title="Asistente RGPD (RAG agéntico)") as demo:
    gr.Markdown("# ⚖️ Asistente RGPD — RAG agéntico\nRecuperación híbrida + reranking + auto-corrección (LangGraph).")
    inp = gr.Textbox(label="Tu pregunta", placeholder="¿Qué derechos tiene el interesado sobre sus datos?",
                     max_length=config.MAX_QUESTION_CHARS)
    btn = gr.Button("Preguntar", variant="primary")
    out = gr.Markdown(label="Respuesta")
    src = gr.Textbox(label="Fuentes citadas", interactive=False)
    btn.click(respond, inputs=inp, outputs=[out, src])
    inp.submit(respond, inputs=inp, outputs=[out, src])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
