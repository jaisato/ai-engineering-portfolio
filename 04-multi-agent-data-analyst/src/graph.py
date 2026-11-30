"""Grafo del analista de datos multi-agente (LangGraph).

Flujo de estados:

    prepare -> plan -> generate_code -> execute --(ok)--------------> report -> END
                            ^                     \\--(error y quedan
                            |                         intentos)------/
                            +----------------------------------------+

Diferenciadores de "producción" (no de juguete):
  - El nodo `execute` corre el código en un SANDBOX Docker aislado (ver sandbox.py).
  - Bucle de RECUPERACIÓN DE ERRORES: si la ejecución falla, el agente ve el stderr
    y regenera el código, con un tope de intentos (MAX_ITERATIONS) para no ciclar.
  - Rastro completo en el estado (history) para depurar y para observabilidad.
  - Human-in-the-loop OPCIONAL vía interrupt_before=["execute"]: un humano puede
    aprobar el código antes de que se ejecute (ver run.py --approve).
  - Observabilidad OPCIONAL con Langfuse mediante callbacks de LangGraph.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

from langgraph.graph import END, StateGraph

from src import config
from src.llm import get_llm
from src.prompts import CODE_PROMPT, FIX_PROMPT, PLAN_PROMPT
from src.report import synthesize_report
from src.sandbox import run_code
from src.state import AnalysisState


# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #
def _schema_preview(path: Path, n_rows: int = 5) -> str:
    """Vista previa segura (lado host): columnas + primeras filas.

    Leemos solo la cabecera y unas filas con la stdlib (sin pandas) para construir
    el prompt. El host NUNCA ejecuta lógica del LLM; solo inspecciona el fichero del
    propio usuario. Todo el cómputo del análisis ocurre dentro del sandbox.
    """
    try:
        with path.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
            reader = csv.reader(fh)
            rows = []
            for i, row in enumerate(reader):
                rows.append(row)
                if i >= n_rows:
                    break
    except Exception as e:  # pragma: no cover  # noqa: BLE001  # la vista previa es opcional: un CSV ilegible no aborta el análisis
        return f"(No se pudo leer la vista previa: {e})"

    if not rows:
        return "(CSV vacío)"
    header = rows[0]
    body = rows[1:]
    lines = [f"Columnas ({len(header)}): " + ", ".join(header), "", "Primeras filas:"]
    lines.append(" | ".join(header))
    for r in body:
        lines.append(" | ".join(r))
    return "\n".join(lines)


_PYTHON_TAGS = {"python", "python3", "py", "py3"}
#: Una palabra sola en la línea de la valla es su etiqueta de lenguaje (python, bash,
#: c++, {r}). Solo admite caracteres con los que no se escribe una sentencia: nada de
#: «=», paréntesis, dos puntos ni espacios.
_LANG_RE = re.compile(r"[\w+#.{}-]+")


def _split_fence_line(line: str) -> tuple[str, str]:
    """(etiqueta, código) de la línea de una valla de apertura.

    ``python`` -> ("python", ""); ``python n=10`` -> ("python", "n=10");
    ``print(1)`` -> ("", "print(1)"). El modelo a veces empieza el código en la
    misma línea que la valla: todo lo que no sea una etiqueta sola, o lo que
    siga a una etiqueta de Python, es código y no se descarta.
    """
    line = line.strip().strip("`").strip()  # el acento de más de una valla de cuatro
    if not line or _LANG_RE.fullmatch(line):
        return line.lower(), ""
    first, *rest = line.split(None, 1)
    if rest and first.lower() in _PYTHON_TAGS:
        return first.lower(), rest[0]
    return "", line


def _extract_code(raw: str) -> str:
    """Quita vallas markdown (```python ... ```) si el modelo las añade.

    Las vallas se emparejan en orden (abre, cierra, abre...): lo que queda entre
    una de apertura y la siguiente es un bloque, y una valla de cierre nunca abre
    otro (con ```print(1)``` seguido de una explicación, se tomaba la explicación
    por el código). Una última valla sin cerrar solo abre un bloque (respuesta
    cortada) si trae etiqueta de Python o si empieza línea y lleva un salto
    detrás; un ``` suelto, por ejemplo dentro de una cadena de un código sin
    vallas, no abre nada. De los bloques se devuelve el primero etiquetado como
    Python; si no hay, el primero sin etiqueta; si tampoco, el primero.

    Antes solo se reconocía la etiqueta ``python`` en minúscula y pegada: con
    ```py o ```Python la etiqueta se quedaba como primera línea del código
    (``NameError: name 'py' is not defined``) y se quemaba un intento del
    sandbox, y un texto previo que empezara por «python» se tomaba por código.
    """
    txt = raw.strip()
    partes = txt.split("```")
    if len(partes) % 2 == 0:  # número impar de vallas: la última no se cerró
        linea, salto, _ = partes[-1].partition("\n")
        abre_linea = not partes[-2].rpartition("\n")[2].strip()
        if _split_fence_line(linea)[0] not in _PYTHON_TAGS and not (salto and abre_linea):
            partes[-2:] = ["```".join(partes[-2:])]
    bloques = []
    # shortcut: dos ``` dentro de una cadena del propio código forman pareja y se toman
    # por un bloque (en main también se partía ahí); distinguirlos pide un parser.
    for bloque in partes[1::2]:  # posiciones impares: dentro de una valla
        linea, _, resto = bloque.partition("\n")
        tag, primera = _split_fence_line(linea)
        cuerpo = "\n".join(p for p in (primera, resto) if p).strip()
        if cuerpo:  # un bloque vacío no es el código
            bloques.append((tag, cuerpo))
    if not bloques:
        return txt
    for preferidas in (_PYTHON_TAGS, {""}):
        for tag, cuerpo in bloques:
            if tag in preferidas:
                return cuerpo
    return bloques[0][1]


# --------------------------------------------------------------------------- #
# Nodos
# --------------------------------------------------------------------------- #
def node_prepare(state: AnalysisState) -> AnalysisState:
    path = Path(state["data_path"])
    return {
        "schema_preview": _schema_preview(path),
        "iterations": 0,
        "history": [],
        "last_ok": False,
        "figures": [],
    }


def node_plan(state: AnalysisState) -> AnalysisState:
    llm = get_llm()
    plan = llm.generate(
        PLAN_PROMPT.format(
            question=state["question"],
            schema_preview=state["schema_preview"],
        )
    )
    return {"plan": plan}


def node_generate_code(state: AnalysisState) -> AnalysisState:
    llm = get_llm()
    history = state.get("history", [])
    if history and not history[-1]["ok"]:
        # Modo reparación: el agente ve su propio error y lo corrige.
        prompt = FIX_PROMPT.format(
            question=state["question"],
            code=history[-1]["code"],
            stderr=history[-1]["stderr"][-2000:],
        )
    else:
        prompt = CODE_PROMPT.format(
            question=state["question"],
            plan=state.get("plan", ""),
            schema_preview=state["schema_preview"],
        )
    code = _extract_code(llm.generate(prompt))
    return {"code": code}


def node_execute(state: AnalysisState) -> AnalysisState:
    result = run_code(state["code"], Path(state["data_path"]))
    iteration = state.get("iterations", 0) + 1
    attempt = {
        "iteration": iteration,
        "code": state["code"],
        "ok": result.ok,
        "stderr": result.stderr,
    }
    history = state.get("history", []) + [attempt]
    return {
        "execution_summary": result.stdout if result.ok else result.summary(),
        "last_ok": result.ok,
        "figures": result.figures,
        "iterations": iteration,
        "history": history,
    }


def node_report(state: AnalysisState) -> AnalysisState:
    if not state.get("last_ok") and state.get("iterations", 0) >= config.MAX_ITERATIONS:
        # Fracaso honesto: no inventamos resultados, informamos del error.
        last = state.get("history", [{}])[-1]
        report = (
            "## No se pudo completar el análisis\n\n"
            f"Tras {state.get('iterations', 0)} intentos, el código generado siguió "
            "fallando en el sandbox. Último error:\n\n"
            f"```\n{last.get('stderr', '')[-1500:]}\n```\n\n"
            "Sugerencia: reformula la pregunta o revisa que el CSV tenga las columnas esperadas."
        )
        return {"report": report}
    return {"report": synthesize_report(state)}


# --------------------------------------------------------------------------- #
# Enrutado condicional tras la ejecución
# --------------------------------------------------------------------------- #
def route_after_execute(state: AnalysisState) -> str:
    if state.get("last_ok"):
        return "report"
    if state.get("iterations", 0) >= config.MAX_ITERATIONS:
        return "report"   # nos rendimos de forma controlada
    return "retry"        # volvemos a generar código viendo el error


# --------------------------------------------------------------------------- #
# Construcción del grafo
# --------------------------------------------------------------------------- #
def build_graph(human_approval: bool = False):
    g = StateGraph(AnalysisState)
    g.add_node("prepare", node_prepare)
    g.add_node("plan", node_plan)
    g.add_node("generate_code", node_generate_code)
    g.add_node("execute", node_execute)
    g.add_node("report", node_report)

    g.set_entry_point("prepare")
    g.add_edge("prepare", "plan")
    g.add_edge("plan", "generate_code")
    g.add_edge("generate_code", "execute")
    g.add_conditional_edges(
        "execute",
        route_after_execute,
        {"retry": "generate_code", "report": "report"},
    )
    g.add_edge("report", END)

    if human_approval:
        # Requiere checkpointer para poder pausar/reanudar (ver run.py --approve).
        from langgraph.checkpoint.memory import MemorySaver

        return g.compile(checkpointer=MemorySaver(), interrupt_before=["execute"])
    return g.compile()
