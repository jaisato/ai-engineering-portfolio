# Portfolio de Ingeniería de IA Aplicada

Cinco proyectos de peso, production-oriented, que cubren el espectro completo de competencias de un ingeniero de IA en 2026: RAG agéntico, destilación + fine-tuning, IA multimodal, sistemas multi-agente y LLMOps de infraestructura.

Cada proyecto es un repositorio autocontenido (código real, Docker, despliegue, datasets y documentación). Están numerados por **orden de aprendizaje recomendado**.

| # | Proyecto | Competencias clave | Carpeta |
|---|----------|--------------------|---------|
| 1 | RAG agéntico sobre el RGPD | Recuperación híbrida, reranking, evaluación (RAGAS), LangGraph, FastAPI | `01-agentic-rag-gdpr/` |
| 2 | SLM especializado por destilación + QLoRA | Datos sintéticos, PEFT/QLoRA (Unsloth), cuantización GGUF, evaluación teacher→student | `02-slm-distillation-qlora/` |
| 3 | Inteligencia documental multimodal | VLMs (Gemini + local), extracción estructurada, chart-to-table | `03-multimodal-doc-intelligence/` |
| 4 | Analista de datos multi-agente | LangGraph, ejecución de código en sandbox, observabilidad, recuperación de fallos | `04-multi-agent-data-analyst/` |
| 5 | Gateway LLM multi-proveedor | Routing, caché semántica, fallback, observabilidad, evaluación de regresión con LLM juez | `05-llm-gateway/` |

## Sinergias entre proyectos

No son cinco islas. Están diseñados para encadenarse:

- El **clasificador/SLM del Proyecto 2** se usa como router de bajo coste en el **Proyecto 5**.
- La **abstracción de LLM** (multi-proveedor) nace en el Proyecto 1 y culmina en el 5.
- La **observabilidad con Langfuse** del Proyecto 4 se reutiliza en el 5.
- Los **patrones de evaluación con LLM-judge** del Proyecto 1 se reutilizan en el 4 y el 5.

## Hardware y entorno objetivo

Diseñado y verificado para:

- **Local:** portátil con RTX 4070 Laptop (8 GB VRAM), 64 GB RAM DDR5, i9-14900HX, NVMe 4.0. Windows 11 Pro + WSL2 (Ubuntu) + Docker Desktop.
- **Nube:** GCP y AWS (despliegues de demo con scale-to-zero, y GPU spot/preemptible para entrenamiento).
- **APIs:** Google AI Studio (Gemini, capa gratuita para desarrollo). Ollama para inferencia 100% local.

> **La restricción real es la VRAM de 8 GB.** En 4-bit cabe inferencia de modelos 7-9B con holgura; el fine-tuning local se hace con Unsloth (QLoRA 7-8B cabe en ~5-6 GB). Lo que no quepa, va a una GPU L4 (24 GB) en GCP/AWS en spot.

## Presupuesto mensual de referencia (130 €)

| Partida | Coste aprox. | Notas |
|---------|--------------|-------|
| Gemini API (desarrollo) | 0 € | Capa gratuita de Google AI Studio |
| Demos (Cloud Run / HF Spaces) | 0-15 € | Scale-to-zero: pagas solo por uso real |
| Entrenamiento P2 (GPU L4 spot) | 5-20 € | ~0,25-0,45 €/h spot; un fine-tune entra en pocas horas |
| Inference Endpoints / Langfuse Cloud | 0-30 € | Opcionales; hay alternativas autohospedadas gratis |
| Margen / experimentos | resto | — |

Con gestión cuidadosa (scale-to-zero, spot, autohospedar Langfuse y Qdrant en local) los 130 €/mes sobran para mantener las 5 demos vivas y entrenar con regularidad.

## Requisitos transversales

Instala una vez en tu WSL2 (Ubuntu):

- Docker Desktop con integración WSL2 activada.
- [`uv`](https://github.com/astral-sh/uv) como gestor de entornos Python (rápido).
- Driver NVIDIA en **Windows** (no dentro de Ubuntu); verifica con `nvidia-smi` dentro de WSL2.
- (Opcional) [Ollama](https://ollama.com) para inferencia local.

Cada proyecto trae su propio `requirements.txt` / `pyproject` y su `README.md` con instrucciones específicas.

## CI

Hay un único workflow, `.github/workflows/ci.yml`, en la raíz del repo: GitHub solo lee los workflows de ahí. En cada push y PR ejecuta, para cada proyecto por separado (una matriz con `working-directory`), `ruff check .`, `pytest` y `python -m compileall` con Python 3.11, usando el workflow reutilizable `python-ci` de `jaisato/.github`. No usa GPU ni claves de API: lo que llama a modelos reales, como la puerta de calidad con LLM juez del Proyecto 5, se ejecuta a mano siguiendo el README de cada proyecto.

## Orden de construcción sugerido

1. **Proyecto 1** — establece tu base de embeddings, vector DB, evaluación y FastAPI.
2. **Proyecto 2** — produce el SLM que reutilizarás en el 5.
3. **Proyecto 3** — relativamente independiente; refresca el portfolio con algo visual.
4. **Proyecto 4** — el más complejo; se beneficia de dominar evaluación y observabilidad.
5. **Proyecto 5** — integra todo y corona con LLMOps + CI/CD.

## Licencia

Código bajo licencia MIT (ver `LICENSE`). Los datasets y modelos descargados conservan sus respectivas licencias; revísalas antes de cualquier uso comercial (especialmente las familias Gemma y Llama).
