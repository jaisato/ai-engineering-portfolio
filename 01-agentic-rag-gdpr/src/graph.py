r"""Capa agéntica con LangGraph.

Grafo de estados:
  decompose -> retrieve -> rerank -> grade --(suficiente)--> generate
                                  \--(insuficiente y quedan intentos)--> refine -> retrieve

El nodo 'grade' usa el LLM para decidir si el contexto basta (patrón corrective-RAG).
'refine' reformula la consulta para mejorar la recuperación. Hay un tope de intentos
para evitar bucles infinitos (un fallo clásico de los sistemas agénticos).
"""
from __future__ import annotations

import re
import threading
from typing import TypedDict

from langgraph.graph import END, StateGraph

from src import config
from src.llm import get_llm
from src.prompts import ANSWER_PROMPT, DECOMPOSE_PROMPT, GRADE_PROMPT, REFINE_PROMPT
from src.rag import format_context
from src.reranker import get_reranker
from src.retriever import HybridRetriever


class RAGState(TypedDict, total=False):
    question: str
    search_query: str
    sub_queries: list[str]
    candidates: list[dict]
    reranked: list[dict]
    sufficient: bool
    attempts: int
    answer: str


_retriever: HybridRetriever | None = None
_reranker = None
_llm = None
_lazy_lock = threading.Lock()


def _lazy():
    """Retriever (BGE-M3 + BM25), reranker y LLM, creados una sola vez por proceso.

    AgenticRAG solo compila el grafo: los modelos se cargan en el primer nodo que
    los usa. Sin candado, las primeras peticiones simultáneas (pool de hilos de
    FastAPI, cola de Gradio) veían ``_retriever is None`` a la vez y cada una
    cargaba su BGE-M3 y su reranker en la GPU: el OOM que ``api.get_engine`` ya
    evitaba para el motor, pero que aquí seguía ocurriendo un nivel más abajo. El
    ``lru_cache`` de get_embedder/get_reranker/get_llm tampoco lo impide: no
    serializa la primera llamada. ``_retriever`` se asigna el último porque es la
    marca de que los tres están listos.
    """
    global _retriever, _reranker, _llm
    if _retriever is None:
        with _lazy_lock:
            if _retriever is None:
                _reranker = get_reranker()
                _llm = get_llm()
                _retriever = HybridRetriever()
    return _retriever, _reranker, _llm


#: Subpreguntas que se usan como mucho: el prompt pide 1-3 y cada una es una
#: búsqueda densa + BM25; un modelo que devuelve una lista larga no la multiplica.
MAX_SUB_QUERIES = 3


def node_decompose(state: RAGState) -> RAGState:
    _, _, llm = _lazy()
    raw = llm.generate(DECOMPOSE_PROMPT.format(question=state["question"]))
    subs = [ln.strip("-• ").strip() for ln in raw.splitlines() if ln.strip()]
    subs = subs[:MAX_SUB_QUERIES] or [state["question"]]
    return {"sub_queries": subs, "search_query": state["question"], "attempts": 0}


def node_retrieve(state: RAGState) -> RAGState:
    retriever, _, _ = _lazy()
    if state.get("attempts", 0) and state.get("search_query"):
        # Tras `refine`: la consulta reformulada sustituye a las subpreguntas.
        queries = [state["search_query"]]
    else:
        # Primera pasada: las subpreguntas de `decompose`. Antes se descartaban
        # salvo que el LLM repitiera la pregunta literal (`search_query` es la
        # pregunta original y casi nunca está entre ellas): la búsqueda usaba solo
        # la pregunta y la descomposición era una llamada al LLM tirada.
        queries = state.get("sub_queries") or [state["question"]]
    seen, merged = set(), []
    for q in queries:
        for d in retriever.retrieve(q):
            if d["id"] not in seen:
                seen.add(d["id"])
                merged.append(d)
    return {"candidates": merged}


def node_rerank(state: RAGState) -> RAGState:
    _, reranker, _ = _lazy()
    top = reranker.rerank(state["question"], state.get("candidates", []), top_n=config.RERANK_TOP_N)
    return {"reranked": top}


#: «SUFICIENTE» como palabra: ni «INSUFICIENTE» ni «AUTOSUFICIENTE» (`_` no cuenta
#: como letra, por «_SUFICIENTE_»).
_SUFFICIENT_RE = re.compile(r"(?<![^\W_])SUFICIENTES?(?![^\W_])")
#: Señales de lo contrario: «INSUFICIENTE» o una negación poco antes de
#: «SUFICIENTE» («no es suficiente», «no hay contexto suficiente»).
_INSUFFICIENT_RE = re.compile(
    r"\bIN[\s-]?SUFICIENTES?\b|\b(?:NO|NI|TAMPOCO)\b(?:\s+\w+){0,3}?\s+SUFICIENTES?\b"
)


def is_sufficient(verdict: str) -> bool:
    """¿El juez dio el contexto por suficiente?

    ``"SUFICIENTE" in verdict`` era cierto también con «INSUFICIENTE», que lo
    contiene: el agente nunca reformulaba y el bucle corrective-RAG era código
    muerto. Tampoco basta con el primer veredicto que aparezca: «No es
    suficiente» o «Sería suficiente si…: INSUFICIENTE» también dicen que no.
    Solo es suficiente si lo dice y nada lo niega; ante la duda, insuficiente
    (cuesta una reformulación, acotada por MAX_REFINE_ATTEMPTS).
    """
    text = verdict.upper()
    return bool(_SUFFICIENT_RE.search(text)) and not _INSUFFICIENT_RE.search(text)


def node_grade(state: RAGState) -> RAGState:
    _, _, llm = _lazy()
    context = format_context(state.get("reranked", []))
    verdict = llm.generate(GRADE_PROMPT.format(question=state["question"], context=context))
    return {"sufficient": is_sufficient(verdict)}


def node_refine(state: RAGState) -> RAGState:
    _, _, llm = _lazy()
    new_q = llm.generate(REFINE_PROMPT.format(question=state["question"]))
    return {"search_query": new_q.strip(), "attempts": state.get("attempts", 0) + 1}


def node_generate(state: RAGState) -> RAGState:
    _, _, llm = _lazy()
    context = format_context(state.get("reranked", []))
    answer = llm.generate(ANSWER_PROMPT.format(context=context, question=state["question"]))
    return {"answer": answer}


def route_after_grade(state: RAGState) -> str:
    if state.get("sufficient"):
        return "generate"
    if state.get("attempts", 0) < config.MAX_REFINE_ATTEMPTS:
        return "refine"
    return "generate"  # nos rendimos con elegancia: respondemos con lo que haya


def build_graph():
    g = StateGraph(RAGState)
    g.add_node("decompose", node_decompose)
    g.add_node("retrieve", node_retrieve)
    g.add_node("rerank", node_rerank)
    g.add_node("grade", node_grade)
    g.add_node("refine", node_refine)
    g.add_node("generate", node_generate)

    g.set_entry_point("decompose")
    g.add_edge("decompose", "retrieve")
    g.add_edge("retrieve", "rerank")
    g.add_edge("rerank", "grade")
    g.add_conditional_edges("grade", route_after_grade, {"generate": "generate", "refine": "refine"})
    g.add_edge("refine", "retrieve")
    g.add_edge("generate", END)
    return g.compile()


class AgenticRAG:
    def __init__(self) -> None:
        self.graph = build_graph()

    def answer(self, question: str) -> dict:
        final = self.graph.invoke({"question": question})
        return {
            "answer": final.get("answer", ""),
            "sources": final.get("reranked", []),
            "contexts": [d["text"] for d in final.get("reranked", [])],
            "attempts": final.get("attempts", 0),
        }


if __name__ == "__main__":
    import sys

    agent = AgenticRAG()
    q = " ".join(sys.argv[1:]) or "¿Cuál es el plazo para notificar una violación de seguridad y a quién?"
    res = agent.answer(q)
    print(res["answer"])
    print(f"\n[refinamientos: {res['attempts']}]")
