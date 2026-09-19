"""CLI del analista de datos multi-agente.

Uso:
    python -m src.run --data ruta/al.csv --question "¿Qué producto vende más?"
    python -m src.run --data ruta/al.csv --question "..." --approve   # human-in-the-loop

Con --approve, el grafo se PAUSA antes de ejecutar cada bloque de código en el
sandbox y te muestra el código para que lo apruebes (o canceles). Es el patrón
human-in-the-loop de LangGraph (interrupt_before), útil cuando el agente actúa
sobre datos sensibles y quieres una persona en el bucle.
"""
from __future__ import annotations

import argparse
import uuid
from pathlib import Path

from src.graph import build_graph


def _print_result(values: dict) -> None:
    print("\n" + "=" * 70)
    print("INFORME")
    print("=" * 70)
    print(values.get("report", "(sin informe)"))
    figs = values.get("figures", [])
    if figs:
        print("\nFiguras generadas:")
        for f in figs:
            print(f"  - {f}")
    print(f"\nIteraciones: {values.get('iterations', 0)}")


def run_simple(data: str, question: str) -> None:
    graph = build_graph(human_approval=False)
    values = graph.invoke({"question": question, "data_path": data})
    _print_result(values)


def run_with_approval(data: str, question: str) -> None:
    graph = build_graph(human_approval=True)
    cfg = {"configurable": {"thread_id": uuid.uuid4().hex}}
    graph.invoke({"question": question, "data_path": data}, cfg)

    while True:
        snap = graph.get_state(cfg)
        if not snap.next:                      # el grafo terminó
            break
        if "execute" in snap.next:
            code = snap.values.get("code", "")
            print("\n" + "-" * 70)
            print("CÓDIGO PENDIENTE DE EJECUCIÓN (sandbox aislado):")
            print("-" * 70)
            print(code)
            ans = input("\n¿Ejecutar este código? [s/N] ").strip().lower()
            if ans not in {"s", "si", "sí", "y", "yes"}:
                print("Ejecución cancelada por el usuario.")
                return
        graph.invoke(None, cfg)                # reanuda hasta la próxima pausa/fin

    _print_result(graph.get_state(cfg).values)


def main() -> None:
    ap = argparse.ArgumentParser(description="Analista de datos multi-agente")
    ap.add_argument("--data", required=True, help="Ruta a un fichero CSV")
    ap.add_argument("--question", required=True, help="Pregunta en lenguaje natural")
    ap.add_argument("--approve", action="store_true", help="Human-in-the-loop")
    args = ap.parse_args()

    if not Path(args.data).exists():
        raise SystemExit(f"No existe el fichero: {args.data}")

    if args.approve:
        run_with_approval(args.data, args.question)
    else:
        run_simple(args.data, args.question)


if __name__ == "__main__":
    main()
