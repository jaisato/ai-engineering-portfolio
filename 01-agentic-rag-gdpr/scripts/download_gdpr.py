"""Descarga el texto del RGPD y lo guarda en data/raw/.

Estrategia de fuentes (en orden de fiabilidad):
1. Hugging Face Datasets: corpus jurídicos de la UE (si está disponible en tu entorno).
2. Fallback MANUAL documentado en el README (EUR-Lex / gdpr-info.eu).

EUR-Lex es la fuente oficial: Reglamento (UE) 2016/679, CELEX 32016R0679.
Este script intenta la vía automatizada; si falla, sigue las instrucciones impresas.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "raw"
OUT.mkdir(parents=True, exist_ok=True)

MANUAL = """
No se pudo descargar automáticamente. Hazlo manualmente (5 minutos):

OPCIÓN A — EUR-Lex (fuente oficial):
  1. Abre: https://eur-lex.europa.eu/legal-content/ES/TXT/?uri=CELEX:32016R0679
  2. Exporta el texto (HTML o PDF) y conviértelo a texto plano.
  3. Guárdalo como data/raw/rgpd_es.txt

OPCIÓN B — gdpr-info.eu (articulado limpio):
  1. https://gdpr-info.eu/  (versión EN) o https://gdpr.eu/
  2. Copia el articulado a data/raw/gdpr_en.txt

OPCIÓN C — Hugging Face:
  Busca datasets de legislación UE (p. ej. 'eurlex', 'multi_eurlex') y filtra CELEX 32016R0679.
"""


def try_huggingface() -> bool:
    try:
        from datasets import load_dataset  # noqa: F401
    except Exception:  # noqa: BLE001  # sonda de dependencia opcional: un datasets ausente o roto no aborta el script
        return False
    # Plantilla: ajusta al dataset concreto que elijas. Se deja desactivado por
    # defecto para no asumir disponibilidad/licencia de un dataset específico.
    print("[i] 'datasets' disponible. Edita try_huggingface() para tu dataset elegido.")
    return False


def main() -> None:
    if try_huggingface():
        print(f"OK: corpus en {OUT}")
        return
    print(MANUAL)
    sys.exit(1)


if __name__ == "__main__":
    main()
