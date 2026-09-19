# Despliegue en Google Cloud Run

Cloud Run encaja perfecto con un gateway sin estado: **scale-to-zero** (0 € en reposo),
HTTPS gestionado y escalado por concurrencia.

## 1. Construir y subir la imagen
```bash
gcloud config set project TU_PROYECTO
gcloud auth configure-docker

docker build -t gcr.io/TU_PROYECTO/llm-gateway:latest .
docker push gcr.io/TU_PROYECTO/llm-gateway:latest
```

## 2. Desplegar
```bash
gcloud run deploy llm-gateway \
  --image gcr.io/TU_PROYECTO/llm-gateway:latest \
  --region europe-west1 \
  --allow-unauthenticated \
  --min-instances 0 \
  --max-instances 5 \
  --memory 1Gi \
  --set-env-vars ROUTER_MODE=rules,ROUTER_STRONG_MODEL=gemini-2.5-pro,ROUTER_CHEAP_MODEL=gemini-2.5-flash \
  --set-secrets GEMINI_API_KEY=gemini-api-key:latest
```
> Guarda la clave en Secret Manager: `gcloud secrets create gemini-api-key --data-file=-`

## 3. Caché en Cloud Run
El contenedor es efímero: la caché en disco (`data/cache`) se pierde al escalar a cero.
Para una caché persistente y compartida entre instancias, cambia el backend a **Qdrant**
(Qdrant Cloud free tier o un contenedor propio) — el principio (embedding + umbral) es
idéntico al de `cache.py`. Para una demo, la caché en memoria por instancia es suficiente.

## Coste (dentro de 130 €/mes)
- Cloud Run: ~0 € en reposo; segundos de CPU por petición.
- LLM: Gemini en capa gratuita para desarrollo; en producción, el router a modelos
  baratos + la caché reducen el grueso del gasto (lo cuantifica `/stats`).
