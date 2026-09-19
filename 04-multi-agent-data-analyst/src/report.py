"""Síntesis del informe final a partir del rastro de ejecución."""
from __future__ import annotations

from src.llm import get_llm
from src.prompts import REPORT_PROMPT
from src.state import AnalysisState


def synthesize_report(state: AnalysisState) -> str:
    llm = get_llm()
    stdout = state.get("execution_summary", "")
    prompt = REPORT_PROMPT.format(
        question=state["question"],
        plan=state.get("plan", ""),
        stdout=stdout[-6000:],
        n_figures=len(state.get("figures", [])),
    )
    return llm.generate(prompt)
