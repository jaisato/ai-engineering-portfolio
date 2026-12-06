# Datasets, fuentes fiables y despliegue

## Datasets recomendados (públicos, en Hugging Face Datasets)

Revisa **siempre la licencia** de cada dataset antes de uso comercial.

| Dataset | Contenido | Uso aquí |
|---------|-----------|----------|
| **DocVQA** | Preguntas sobre documentos escaneados | QA documental, evaluación de comprensión |
| **FUNSD** | Formularios escaneados anotados | Extracción de campos clave-valor |
| **SROIE** | Recibos (ICDAR 2019) | Extracción de importes, fechas, comercio |
| **CORD** | Recibos con anotación rica | Líneas de detalle, totales |
| **RVL-CDIP** | 400k documentos en 16 clases | Clasificación de tipo de documento |
| **ChartQA / PlotQA** | Preguntas sobre gráficos | Evaluar el módulo chart-to-table |

Para crear tu set de evaluación (`data/eval/labels.jsonl`):

```jsonl
{"image": "data/eval/img_001.png", "gold": {"doc_type": "factura", "issuer": "ACME SL", "total": 1210.0, "currency": "EUR"}}
{"image": "data/eval/img_002.png", "gold": {"doc_type": "recibo", "total": 34.5, "currency": "EUR"}}
```

Anota 30-50 documentos a mano para una evaluación honesta frontera-vs-local.

## Privacidad: el argumento del backend local

En sanidad, banca o legal, **enviar documentos a una API externa puede ser inviable**
por normativa (incluido el propio RGPD del Proyecto 1). El backend local resuelve esto:
los datos nunca salen de tu infraestructura. La pregunta de ingeniería es *cuánta
exactitud cuesta* esa privacidad — y por eso `evaluate.py` compara ambos backends.

## Despliegue de la demo

### Hugging Face Spaces (backend Gemini, recomendado para portfolio)

1. Space con SDK Gradio; sube `app.py`, `src/`, `requirements.txt`.
2. README con frontmatter:
   ```yaml
   ---
   title: Inteligencia Documental Multimodal
   emoji: 📄
   sdk: gradio
   app_file: app.py
   python_version: "3.11"
   ---
   ```
   `python_version`: `requirements.txt` exige Pillow 13, que necesita Python 3.11 o
   posterior, y un Space usa 3.10 si no se le indica otra (la misma 3.11 que el
   `Dockerfile` y el CI).
3. Secreto `GEMINI_API_KEY` en *Settings*. Variable `VLM_BACKEND=gemini`.

> El backend **local** requiere GPU. En HF necesitarías un Space con GPU (de pago).
> Para portfolio, despliega la demo con Gemini y muestra el backend local en un vídeo
> o ejecutándolo en tu máquina durante una entrevista.

### Google Cloud Run (backend Gemini)

```bash
gcloud builds submit --tag gcr.io/TU_PROYECTO/doc-intel
gcloud run deploy doc-intel --image gcr.io/TU_PROYECTO/doc-intel \
  --region europe-west1 --allow-unauthenticated \
  --min-instances 0 --memory 1Gi \
  --set-secrets GEMINI_API_KEY=gemini-key:latest \
  --set-env-vars VLM_BACKEND=gemini
```

## Notas de VRAM (backend local)

- Qwen2.5-VL-3B o Gemma-3-4B en 4-bit caben en 8 GB; deja margen para la imagen
  procesada. Si te quedas sin VRAM, baja `MAX_NEW_TOKENS` o usa Moondream2 (más pequeño).
- En CPU funciona pero es lento; úsalo solo para pruebas puntuales.
