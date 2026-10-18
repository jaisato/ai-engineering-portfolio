# Proyecto 1 — RAG agéntico sobre el RGPD

Sistema de Recuperación Aumentada por Generación (RAG) **production-oriented** sobre el
Reglamento General de Protección de Datos. Responde preguntas jurídicas con **citas
verificables** y se auto-corrige cuando el contexto recuperado es insuficiente.

No es un RAG de juguete: incorpora las cuatro piezas que distinguen a un sistema serio:
**recuperación híbrida, reranking, evaluación cuantitativa y una capa agéntica con control de flujo.**

## ¿Por qué este proyecto?

El 80% de los RAG que se ven en demos fallan en producción por las mismas razones:
chunking ingenuo que parte ideas por la mitad, recuperación solo-densa que no encuentra
términos exactos (números de artículo, siglas), ausencia de evaluación (nadie sabe si
"mejorar el prompt" mejoró algo), y alucinaciones sin control. Este proyecto ataca las cuatro.

## Arquitectura

```
                    ┌─────────────────────────── LangGraph (capa agéntica) ──────────────────────────┐
                    │                                                                                  │
   Pregunta ─▶ [decompose] ─▶ [retrieve] ─▶ [rerank] ─▶ [grade] ──suficiente──▶ [generate] ─▶ Respuesta
                    │              ▲             │            │                                  + citas
                    │              │             │            └──insuficiente──▶ [refine] ──┐
                    │              └─────────────────────────────────────────────────────────┘
                    │                            (tope de intentos para evitar bucles)
                    └──────────────────────────────────────────────────────────────────────────────┘

  retrieve  = denso (BGE-M3 + Qdrant)  ⊕  disperso (BM25)  ──RRF──▶ candidatos
  rerank    = cross-encoder (BGE-reranker-v2-m3) → top-N
  generate  = LLM (Gemini Flash | Ollama) con prompt anti-alucinación + citas obligatorias
```

### Decisiones de ingeniería (qué se eligió y por qué)

| Componente | Elección | Razonamiento |
|------------|----------|--------------|
| Embeddings | **BGE-M3** (fp16) | Multilingüe, denso+disperso en un modelo, ~2.3 GB VRAM en fp16. |
| Distancia | **Coseno** | BGE-M3 está entrenado para similitud coseno; otra métrica degrada el recall. |
| Chunking | **Estructural por artículo** | El RGPD tiene fronteras naturales (artículos); respetarlas mejora la coherencia del contexto frente al corte ciego por tamaño. |
| Recuperación | **Híbrida (denso + BM25 + RRF)** | El denso falla con términos exactos ("art. 33", "DPO"); BM25 los capta. RRF fusiona sin calibrar escalas. |
| Reranking | **Cross-encoder BGE v2-m3** | El recuperador maximiza recall; el reranker maximiza precision. Es la mejora barata de mayor impacto. |
| Orquestación | **LangGraph** | Patrón corrective-RAG: el agente evalúa su propio contexto y reformula si hace falta. Stateful y observable. |
| LLM | **Abstracción enchufable** | Gemini (gratis, dev) u Ollama (local). Mismo código, distinta env var. Siembra el Proyecto 5. |
| Evaluación | **RAGAS** | Métricas reproducibles (faithfulness, relevancy, precision, recall) para una tabla de ablación con números, no intuiciones. |

## Requisitos

- WSL2 (Ubuntu) + Docker Desktop, RTX 4070 (8 GB) — o CPU (más lento).
- Python 3.11, `uv`.
- Clave de **Gemini** (gratis en [Google AI Studio](https://aistudio.google.com/apikey)) **o** Ollama instalado.

## Puesta en marcha (entorno local con Docker)

### 1. Entorno Python + PyTorch CUDA

```bash
uv venv --python 3.11 && source .venv/bin/activate
# torch con CUDA PRIMERO (verifica la versión vigente en pytorch.org):
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
uv pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # debe imprimir True
```

### 2. Levanta Qdrant

```bash
docker compose up -d qdrant
# Verifica el panel: http://localhost:6333/dashboard
```

### 3. Configura secretos

```bash
cp .env.example .env
# edita .env y pon tu GEMINI_API_KEY (y GOOGLE_API_KEY, misma clave, para RAGAS)
```

### 4. Consigue el corpus (RGPD)

```bash
python -m scripts.download_gdpr   # imprime instrucciones si no hay vía automática
```

Coloca el texto del RGPD en `data/raw/` (`.txt` o `.md`). Fuentes fiables:

- **EUR-Lex (oficial):** Reglamento (UE) 2016/679 — CELEX **32016R0679**. <https://eur-lex.europa.eu/eli/reg/2016/679/oj>
- **gdpr-info.eu:** articulado limpio en inglés. <https://gdpr-info.eu/>
- **Hugging Face:** datasets `multi_eurlex`, `eurlex` (filtra por CELEX 32016R0679).

### 5. Ingesta e índice

```bash
python -m src.ingest
# -> "Indexados N chunks ..." y data/chunks.jsonl creado (para BM25)
```

### 6. Pregunta

```bash
# CLI agéntica
python -m src.ask --agent
# o pipeline simple (baseline)
python -m src.ask

# o API
uvicorn src.api:app --reload --port 8000
curl -s localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question":"¿Plazo para notificar una brecha de seguridad?"}' | jq
# con RAG_API_KEY definido (obligatorio fuera de local), añade:
#   -H "Authorization: Bearer $RAG_API_KEY"

# o demo visual
python app.py   # http://localhost:7860
```

## Evaluación (la parte que da peso al proyecto)

```bash
python -m eval.evaluate --mode agent     # pipeline agéntico
python -m eval.evaluate --mode simple    # baseline
```

Compara ambos para construir tu **tabla de ablación**. Ejemplo del tipo de tabla
que debes generar y comentar en tu portfolio (rellena con TUS números):

| Configuración | faithfulness | answer_relevancy | context_precision | context_recall |
|---------------|:---:|:---:|:---:|:---:|
| Denso solo (baseline) | … | … | … | … |
| + BM25 + RRF (híbrido) | … | … | … | … |
| + reranking | … | … | … | … |
| + agente (corrective) | … | … | … | … |

El golden set de muestra está en `eval/golden_set.jsonl` (5 preguntas). **Amplíalo a
50-100** para que las métricas sean estadísticamente significativas.

## Despliegue a producción (demo)

Ver **`deploy/cloud_run.md`** (Hugging Face Spaces y Google Cloud Run, con scale-to-zero
y Qdrant Cloud free tier). Coste de demo: ~0 € dentro de tu presupuesto.

## Estructura

```
01-agentic-rag-gdpr/
├── src/
│   ├── config.py        # configuración por env vars
│   ├── embeddings.py    # BGE-M3 (fp16)
│   ├── chunking.py      # chunking estructural por artículo
│   ├── ingest.py        # carga + index Qdrant + persiste chunks (BM25)
│   ├── retriever.py     # híbrido: denso + BM25 + RRF
│   ├── reranker.py      # cross-encoder
│   ├── llm.py           # abstracción Gemini/Ollama
│   ├── prompts.py       # prompts anti-alucinación + citas
│   ├── rag.py           # pipeline simple (baseline)
│   ├── graph.py         # capa agéntica (LangGraph)
│   ├── ask.py           # CLI
│   └── api.py           # FastAPI
├── eval/
│   ├── golden_set.jsonl # preguntas + ground_truth
│   └── evaluate.py      # RAGAS
├── scripts/download_gdpr.py
├── deploy/cloud_run.md
├── app.py               # demo Gradio (entrypoint HF Spaces)
├── Dockerfile · docker-compose.yml · Makefile
└── requirements.txt · .env.example
```

## Roadmap de mejoras (para iterar)

- Vectores **dispersos nativos de Qdrant** (en vez de BM25 en memoria) → escala a millones de chunks.
- **Reescritura de consultas** multi-hop y expansión con HyDE.
- **Citas a nivel de span** (resaltar la frase exacta, no solo el chunk).
- Ampliar corpus: **AI Act** (Reglamento UE 2024/1689) + normativa nacional (LOPDGDD).
- Trazas con **Langfuse** (reutilizable desde el Proyecto 4).

## Notas de versión

Las APIs de LangGraph, RAGAS y `google-genai` evolucionan rápido. Si algo falla tras
instalar, fija las versiones del `requirements.txt` y consulta el changelog de la
librería afectada. El diseño (módulos desacoplados) está pensado para absorber estos cambios.


### Correcciones de fiabilidad

El fragmentador conserva el preámbulo anterior al primer artículo con article=None y valida los límites de tamaño y solapamiento.
