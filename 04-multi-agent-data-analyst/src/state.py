"""Estado compartido del grafo LangGraph.

En LangGraph el estado es un diccionario tipado que fluye entre nodos. Cada nodo
recibe el estado y devuelve un parche (un dict parcial) que se fusiona. Modelar
bien el estado es la mitad del diseño de un agente: aquí guardamos no solo el
resultado, sino TODO el rastro de intentos (history), que es lo que permite
depurar y, sobre todo, recuperarse de errores.
"""
from __future__ import annotations

from typing import TypedDict


class Attempt(TypedDict):
    iteration: int
    code: str
    ok: bool
    stderr: str


class AnalysisState(TypedDict, total=False):
    # Entrada
    question: str            # pregunta del usuario en lenguaje natural
    data_path: str           # ruta al CSV a analizar

    # Contexto derivado (lado host, seguro)
    schema_preview: str      # columnas + primeras filas para guiar al LLM

    # Trabajo del agente
    plan: str                # plan de análisis en pasos
    code: str                # código Python vigente
    execution_summary: str   # resumen del último ExecutionResult
    last_ok: bool            # ¿la última ejecución fue correcta?
    figures: list[str]       # rutas a figuras PNG generadas
    iterations: int          # nº de ejecuciones realizadas
    history: list[Attempt]   # rastro completo de intentos (para depurar/recuperar)

    # Salida
    report: str              # informe final en Markdown
