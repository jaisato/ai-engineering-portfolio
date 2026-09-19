r"""Capa agéntica con LangGraph.

Grafo de estados:
  decompose -> retrieve -> rerank -> grade --(suficiente)--> generate
                                  \--(insuficiente y quedan intentos)--> refine -> retrieve

El nodo 'grade' usa el LLM para decidir si el contexto basta (patrón corrective-RAG).
'refine' reformula la consulta para mejorar la recuperación. Hay un tope de intentos
para evitar bucles infinitos (un fallo clásico de los sistemas agénticos).
"""
from __future__ import annotations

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


def _lazy():
    global _retriever, _reranker, _llm
    if _retriever is None:
        _retriever = HybridRetriever()
        _reranker = get_reranker()
        _llm = get_llm()
    return _retriever, _reranker, _llm


def node_decompose(state: RAGState) -> RAGState:
    _, _, llm = _lazy()
    raw = llm.generate(DECOMPOSE_PROMPT.format(question=state["question"]))
    subs = [ln.strip("-• ").strip() for ln in raw.splitlines() if ln.strip()]
    subs = subs or [state["question"]]
    return {"sub_queries": subs, "search_query": state["question"], "attempts": 0}


def node_retrieve(state: RAGState) -> RAGState:
    retriever, _, _ = _lazy()
    queries = state.get("sub_queries", [state["question"]])
    if state.get("search_query") and state["search_query"] not in queries:
        queries = [state["search_query"]]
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


def node_grade(state: RAGState) -> RAGState:
    _, _, llm = _lazy()
    context = format_context(state.get("reranked", []))
    verdict = llm.generate(GRADE_PROMPT.format(question=state["question"], context=context))
    return {"sufficient": "SUFICIENTE" in verdict.upper()}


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
