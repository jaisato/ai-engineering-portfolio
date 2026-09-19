"""CLI interactiva. Permite alternar entre el pipeline simple y el agéntico."""
from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG RGPD")
    parser.add_argument("--agent", action="store_true", help="usar la versión agéntica (LangGraph)")
    args = parser.parse_args()

    if args.agent:
        from src.graph import AgenticRAG

        engine = AgenticRAG()
        print("Modo AGÉNTICO (LangGraph). Escribe tu pregunta (o 'salir').")
    else:
        from src.rag import RAGPipeline

        engine = RAGPipeline()
        print("Modo SIMPLE (híbrido + reranking). Escribe tu pregunta (o 'salir').")

    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"salir", "exit", "quit"}:
            break
        if not q:
            continue
        res = engine.answer(q)
        print("\n--- RESPUESTA ---\n" + res["answer"])
        print("\n--- FUENTES ---")
        for s in res["sources"]:
            art = f" · art. {s['article']}" if s.get("article") else ""
            score = s.get("rerank_score", s.get("rrf_score", 0.0))
            print(f"  [{s['source']}{art}]  score={score:.3f}")


if __name__ == "__main__":
    main()
