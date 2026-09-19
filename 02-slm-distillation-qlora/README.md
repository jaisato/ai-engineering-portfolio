# Proyecto 2 — SLM especializado por destilación + QLoRA

Entrena un **Small Language Model (SLM)** que iguala a un modelo frontera en una tarea
concreta —**extracción estructurada de facturas (texto → JSON)**— a una fracción del
coste, la latencia y con ejecución **local/privada**. Demuestra el ciclo completo de
**destilación de conocimiento + fine-tuning eficiente (QLoRA) + cuantización + evaluación**.

## ¿Por qué este proyecto?

La pregunta de negocio que todo equipo se hace: *"¿Necesito pagar GPT-4/Gemini por cada
extracción, o puedo destilar esa capacidad a un modelo de 4B que corre en mi propia GPU?"*
Este proyecto responde con números. Es la competencia que separa a quien *usa* LLMs de
quien *los produce*.

## Pipeline

```
  TEACHER (Gemini)                  STUDENT (Qwen3-4B / Gemma-3-4B)
  ───────────────                   ──────────────────────────────
  1. Genera facturas sintéticas     4. Fine-tuning QLoRA (Unsloth, 4-bit)
  2. Extrae JSON estructurado   ──▶     sobre los pares validados
  3. Validación Pydantic            5. Merge 16-bit + export GGUF (Q4_K_M)
     (descarta lo inválido)         6. Evaluación: base vs student vs teacher
```

### Decisiones de ingeniería

| Decisión | Elección | Razonamiento |
|----------|----------|--------------|
| Datos | **Sintéticos del teacher + validación Pydantic** | Sin anotación manual; el esquema actúa como filtro de calidad. Test set separado para evitar leakage. |
| Student | **Qwen3-4B 4-bit** (o Gemma-3-4B / Llama-3.2-3B) | Cabe en 8 GB con QLoRA; Apache-2.0 en el caso de Qwen. |
| Método | **QLoRA (Unsloth)** | Entrena solo adaptadores LoRA sobre pesos 4-bit congelados; ~5-6 GB VRAM, ~2x más rápido. |
| Cuantización | **GGUF Q4_K_M** | Punto dulce calidad/tamaño para servir en CPU/Ollama. |
| Evaluación | **field-accuracy + json-valid-rate + latencia/coste** | Mide lo que importa para la tarea, no perplejidad genérica. |

## Requisitos

- GPU para entrenar: RTX 4070 (8 GB) en WSL2 **o** L4 spot en la nube (ver `deploy/`).
- Python 3.11, `uv`, clave de **Gemini** (teacher).
- **Unsloth** instalado según su guía oficial (sensible a la versión de CUDA/torch).

## Puesta en marcha

```bash
uv venv --python 3.11 && source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
uv pip install -r requirements.txt        # incluye unsloth, trl, transformers...
cp .env.example .env                       # añade GEMINI_API_KEY

# 1) Destilación de datos (teacher genera y etiqueta)
python -m src.generate_dataset            # -> data/train.jsonl, data/test.jsonl

# 2) Fine-tuning QLoRA (en GPU)
python -m src.train_qlora                 # -> outputs/qlora-invoice + merged-16bit

# 3) Evaluación comparativa
python -m src.evaluate

# 4) Export a GGUF (para Ollama/llama.cpp)
python -m src.export_gguf

# 5) Demo
python app.py                             # http://localhost:7860
```

> **Empieza con `N_TRAIN=300`** para validar el pipeline de extremo a extremo rápido y
> barato. Cuando funcione, súbelo a 2.000-10.000 para calidad de producción.

## Resultados a documentar (tabla clave del proyecto)

Rellena con TUS números tras evaluar. Este es el entregable que da valor al portfolio:

| Modelo | json_valid_rate | field_accuracy | latencia/doc | coste/1k docs |
|--------|:---:|:---:|:---:|:---:|
| Base (Qwen3-4B sin fine-tune) | … | … | … | local ≈ 0 |
| **Student (fine-tuneado)** | … | … | … | local ≈ 0 |
| Teacher (Gemini) | … | … | … | $ por API |

La tesis a demostrar: *el student fine-tuneado se acerca al teacher en field-accuracy a
coste ~0 y con datos que nunca salen de tu infraestructura.*

## Despliegue y entrenamiento en la nube

Ver **`deploy/cloud_training_gcp.md`**: GPU L4 spot en GCP/AWS, publicación en HF Hub,
y servir la demo con Ollama + GGUF. Disciplina de coste incluida (spot + apagar la VM).

## Datasets / fuentes fiables

El proyecto **genera sus datos** (sintéticos). Para validar con datos reales: **SROIE,
FATURA, DocILE, RVL-CDIP** (en Hugging Face Datasets; revisa licencias). Para documentos
reales sin OCR, ver el **Proyecto 3** (multimodal).

## Estructura

```
02-slm-distillation-qlora/
├── src/
│   ├── config.py
│   ├── schema.py            # esquema Pydantic (contrato de extracción)
│   ├── generate_dataset.py  # destilación de datos (teacher)
│   ├── train_qlora.py       # fine-tuning QLoRA (Unsloth)
│   ├── infer.py             # inferencia del student
│   ├── evaluate.py          # base vs student vs teacher
│   └── export_gguf.py       # cuantización GGUF
├── deploy/cloud_training_gcp.md
├── app.py · Dockerfile · requirements.txt · requirements-infer.txt · .env.example
```

## Notas de versión

Unsloth, TRL y Transformers cambian con frecuencia (nombres de args de `SFTConfig`,
métodos de export). Si algo rompe, alinéate con la versión de Unsloth instalada y su
README oficial. El flujo conceptual (datos → QLoRA → merge → GGUF → eval) es estable.
