# Proyecto 3 — Inteligencia documental multimodal

Sistema que **entiende documentos a partir de su imagen** (sin OCR explícito) usando
modelos visión-lenguaje (VLM). Extrae datos estructurados de facturas, recibos y nóminas,
y convierte **gráficos en tablas** (chart-to-table). Ofrece **dos backends intercambiables**:
frontera (Gemini) y local (VLM en tu RTX 4070), para razonar el trade-off privacidad/coste/calidad.

## ¿Por qué este proyecto?

El OCR tradicional + reglas es frágil: cada plantilla nueva rompe el parser. Los VLM
"leen" el documento como lo haría una persona, generalizando a formatos no vistos. Y lo
verdaderamente diferencial: demostrar que un **VLM local de 3-4B** puede ser
"suficientemente bueno" para mantener documentos sensibles **dentro de tu infraestructura**.

## Arquitectura

```
                         ┌─────────── BACKEND (intercambiable por env var) ───────────┐
   Imagen (doc/gráfico) ─┤                                                             ├─▶ JSON / Tabla
                         │  gemini  → Gemini multimodal (nube, máxima calidad)         │   (validado
                         │  local   → Qwen2.5-VL / Gemma-3 4-bit (privado, coste 0)    │    con Pydantic)
                         └─────────────────────────────────────────────────────────────┘

   Tareas:  Documento → JSON (esquema Document)   |   Gráfico → Tabla (esquema TableExtraction)
```

### Decisiones de ingeniería

| Decisión | Elección | Razonamiento |
|----------|----------|--------------|
| Enfoque | **VLM (imagen→datos)** en vez de OCR+reglas | Generaliza a plantillas nuevas; menos frágil. |
| Backend dual | **Gemini + VLM local**, misma interfaz | Permite medir privacidad/coste vs. calidad sin reescribir. |
| Modelo local | **Qwen2.5-VL-3B / Gemma-3-4B 4-bit** | Capacidad multimodal real en 8 GB de VRAM. |
| Salida | **Pydantic como contrato** | Validación estricta; lo que no valida se detecta. |
| Extra | **Chart-to-table** | Tarea de alto valor: liberar datos atrapados en gráficos. |

## Requisitos

- Para backend **gemini**: clave de Google AI Studio (sin GPU).
- Para backend **local**: RTX 4070 (8 GB) en WSL2 + `torch` CUDA + `transformers` reciente.
- Python 3.11, `uv`.

## Puesta en marcha (local con Docker)

### Backend Gemini (rápido, sin GPU)

```bash
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env            # VLM_BACKEND=gemini, GEMINI_API_KEY=...

python app.py                   # http://localhost:7860
# o con Docker:
docker compose up --build
```

### Backend local (privado, en tu GPU)

```bash
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# en .env: VLM_BACKEND=local  y  LOCAL_VLM=Qwen/Qwen2.5-VL-3B-Instruct
python -m src.extract_local data/eval/img_001.png
```

### Uso por CLI

```bash
# Documento → JSON (Gemini)
python -m src.extract_gemini ruta/a/factura.png
# Gráfico → tabla
python -m src.chart_to_table ruta/a/grafico.png
```

## Evaluación (frontera vs local)

Crea `data/eval/labels.jsonl` con imágenes anotadas (ver `deploy/datasets.md`) y ejecuta:

```bash
python -m src.evaluate --backend gemini
python -m src.evaluate --backend local
```

Tabla a documentar (rellena con TUS números):

| Backend | json_valid_rate | field_accuracy | latencia/doc | coste | privacidad |
|---------|:---:|:---:|:---:|:---:|:---:|
| Gemini (frontera) | … | … | … | $ API | datos salen |
| **Local (Qwen2.5-VL)** | … | … | … | ≈ 0 | datos quedan |

La conclusión a defender: *cuánta exactitud cuesta la privacidad*, con datos, no opiniones.

## Datasets y despliegue

Ver **`deploy/datasets.md`**: DocVQA, FUNSD, SROIE, CORD, RVL-CDIP, ChartQA (con enlaces y
licencias), cómo montar tu set de evaluación, y despliegue en HF Spaces / Cloud Run.

## Estructura

```
03-multimodal-doc-intelligence/
├── src/
│   ├── config.py
│   ├── schema.py            # Document + TableExtraction (contratos)
│   ├── extract_gemini.py    # backend frontera
│   ├── extract_local.py     # backend local (VLM 4-bit)
│   ├── chart_to_table.py    # gráfico → tabla
│   └── evaluate.py          # comparativa frontera vs local
├── deploy/datasets.md
├── app.py · Dockerfile · docker-compose.yml · requirements.txt · .env.example
```

## Roadmap

- **PDF multipágina** (no solo imagen única): paginar y agregar.
- **Bounding boxes / grounding** para resaltar de dónde sale cada dato.
- **Fine-tuning del VLM local** con QLoRA (puente con el Proyecto 2) para cerrar la
  brecha con el modelo frontera en tu dominio concreto.

## Notas de versión

La API de VLMs en `transformers` evoluciona (clases `AutoModelForImageTextToText`,
plantillas de chat con imágenes). Si un modelo concreto no carga, revisa su tarjeta en
Hugging Face: cada familia (Qwen2.5-VL, Gemma-3, etc.) tiene matices en el preprocesado.
