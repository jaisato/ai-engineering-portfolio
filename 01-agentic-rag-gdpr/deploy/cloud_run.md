# Despliegue a producción (demo)

Dos rutas. Para un portfolio, **Hugging Face Spaces** es la más rápida y vistosa;
**Cloud Run** es la más "seria" (API real con autoescalado y scale-to-zero).

## Arquitectura de despliegue

El reto es que el RAG necesita **Qdrant** además de la app. Opciones:

| Vector store en prod | Cómo | Coste |
|----------------------|------|-------|
| **Qdrant Cloud (free tier)** | clúster gratuito; apunta `QDRANT_URL` a él | 0 € |
| Qdrant en la misma VM/contenedor | solo para demos pequeñas | bajo |
| Embebido (sustituir por FAISS/Chroma local) | requiere adaptar `retriever.py` | 0 € |

Recomendado: **Qdrant Cloud free tier** + app en Cloud Run/Spaces. La ingesta la
ejecutas una vez apuntando a ese Qdrant remoto.

## Opción A — Hugging Face Spaces (recomendada para demo)

1. Crea un Space (SDK: Gradio).
2. Sube `app.py`, `requirements.txt`, la carpeta `src/` y un `README.md` con frontmatter:

   ```yaml
   ---
   title: Asistente RGPD RAG
   emoji: ⚖️
   colorFrom: blue
   colorTo: indigo
   sdk: gradio
   app_file: app.py
   ---
   ```
3. En *Settings → Variables and secrets* añade `GEMINI_API_KEY`, `QDRANT_URL`
   (tu Qdrant Cloud), `GOOGLE_API_KEY`.
4. El Space construye e inicia `app.py` en el puerto 7860 automáticamente.

> Nota VRAM/CPU: en el tier gratuito (CPU) BGE-M3 y el reranker funcionan, pero
> lentos. Para demo es aceptable. Si quieres velocidad, usa un Space con GPU
> (de pago) o externaliza embeddings a una API.

## Opción B — Google Cloud Run

```bash
# 1) Autenticación y proyecto
gcloud auth login
gcloud config set project TU_PROYECTO

# 2) Build & push con Cloud Build
gcloud builds submit --tag gcr.io/TU_PROYECTO/gdpr-rag

# 3) Deploy con scale-to-zero (no pagas cuando no hay tráfico)
gcloud run deploy gdpr-rag \
  --image gcr.io/TU_PROYECTO/gdpr-rag \
  --region europe-west1 \
  --platform managed \
  --allow-unauthenticated \
  --min-instances 0 --max-instances 2 \
  --memory 2Gi --cpu 2 \
  --set-env-vars QDRANT_URL=https://TU-CLUSTER.qdrant.io,USE_AGENT=true \
  --set-secrets GEMINI_API_KEY=gemini-key:latest,GOOGLE_API_KEY=google-key:latest,RAG_API_KEY=rag-api-key:latest
```

`--allow-unauthenticated` deja el servicio accesible desde Internet: `RAG_API_KEY`
es lo que impide que cualquiera gaste tu cuota de Gemini con `/ask`. Los clientes
envían `Authorization: Bearer <clave>`.

Crea los secretos antes con Secret Manager:
```bash
echo -n "TU_CLAVE" | gcloud secrets create gemini-key --data-file=-
```

## Coste estimado (dentro de tu presupuesto de 130 €/mes)

- Qdrant Cloud free tier: **0 €**.
- Cloud Run scale-to-zero: prácticamente **0 €** en demo (pagas por request/CPU-segundo).
- Gemini API: capa gratuita para volúmenes de demo.
- HF Space CPU: **0 €**.

## Checklist pre-despliegue

- [ ] Índice construido contra el Qdrant de producción (no el local).
- [ ] Variables/secretos configurados (sin claves en el código).
- [ ] `/health` responde 200.
- [ ] Una pregunta de prueba devuelve respuesta con citas.
