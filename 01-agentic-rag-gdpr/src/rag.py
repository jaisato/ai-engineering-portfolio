"""Pipeline RAG simple (no agéntico): híbrido + reranking + generación.
Útil como baseline y para la evaluación comparativa frente al agente."""
from __future__ import annotations

from src import config
from src.llm import get_llm
from src.prompts import ANSWER_PROMPT
from src.reranker import get_reranker
from src.retriever import HybridRetriever


def format_context(docs: list[dict]) -> str:
    lines = []
    for d in docs:
        art = f" · art. {d['article']}" if d.get("article") else ""
        lines.append(f"[{d['source']}{art}] {d['text']}")
    return "\n\n".join(lines)


class RAGPipeline:
    def __init__(self) -> None:
        self.retriever = HybridRetriever()
        self.reranker = get_reranker()
        self.llm = get_llm()

    def answer(self, question: str) -> dict:
        candidates = self.retriever.retrieve(question)
        top = self.reranker.rerank(question, candidates, top_n=config.RERANK_TOP_N)
        context = format_context(top)
        prompt = ANSWER_PROMPT.format(context=context, question=question)
        return {"answer": self.llm.generate(prompt), "sources": top, "contexts": [d["text"] for d in top]}


if __name__ == "__main__":
    import sys

    rag = RAGPipeline()
    q = " ".join(sys.argv[1:]) or "¿Qué derechos tiene el interesado sobre sus datos?"
    res = rag.answer(q)
    print(res["answer"])
