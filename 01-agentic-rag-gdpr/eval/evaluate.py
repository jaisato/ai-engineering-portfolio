"""Harness de evaluación — el corazón del proyecto.

Mide la calidad del RAG con RAGAS sobre el golden set:
  - faithfulness:      ¿la respuesta se sostiene en el contexto? (anti-alucinación)
  - answer_relevancy:  ¿responde realmente a la pregunta?
  - context_precision: ¿el contexto recuperado es relevante y bien ordenado?
  - context_recall:    ¿se recuperó la información necesaria? (usa ground_truth)

Permite comparar configuraciones (simple vs agéntico, con/sin reranker) para
construir la TABLA DE ABLACIÓN que da peso al proyecto.

Uso:
  python -m eval.evaluate --mode agent      # evalúa el pipeline agéntico
  python -m eval.evaluate --mode simple     # evalúa el pipeline simple
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "eval" / "golden_set.jsonl"


def load_golden() -> list[dict]:
    return [json.loads(line) for line in GOLDEN.open(encoding="utf-8")]


def build_engine(mode: str):
    if mode == "agent":
        from src.graph import AgenticRAG

        return AgenticRAG()
    from src.rag import RAGPipeline

    return RAGPipeline()


def run(mode: str) -> None:
    from datasets import Dataset

    # RAGAS necesita un LLM-judge y embeddings. Aquí se usan los de Gemini vía
    # langchain-google-genai. Asegura GEMINI_API_KEY/GOOGLE_API_KEY en el entorno.
    from langchain_google_genai import (
        ChatGoogleGenerativeAI,
        GoogleGenerativeAIEmbeddings,
    )
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    from src import config

    judge = LangchainLLMWrapper(ChatGoogleGenerativeAI(model=config.GEMINI_MODEL,
                                                        google_api_key=config.GEMINI_API_KEY))
    emb = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(model="models/text-embedding-004",
                                     google_api_key=config.GEMINI_API_KEY)
    )

    engine = build_engine(mode)
    golden = load_golden()

    rows = {"question": [], "answer": [], "contexts": [], "ground_truth": []}
    for item in golden:
        res = engine.answer(item["question"])
        rows["question"].append(item["question"])
        rows["answer"].append(res["answer"])
        rows["contexts"].append(res["contexts"])
        rows["ground_truth"].append(item["ground_truth"])

    ds = Dataset.from_dict(rows)
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
    result = evaluate(ds, metrics=metrics, llm=judge, embeddings=emb)
    print(f"\n=== RAGAS · modo={mode} ===")
    print(result)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["simple", "agent"], default="agent")
    args = parser.parse_args()
    run(args.mode)


if __name__ == "__main__":
    main()
