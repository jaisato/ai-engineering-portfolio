# Imagen de la aplicación (API + demo). El embedder/reranker corren en CPU dentro
# del contenedor por defecto; para GPU usa --gpus all y una base CUDA (ver README).
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# torch CPU dentro del contenedor de demo (la GPU local se usa fuera de Docker).
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000 7860
# Por defecto arranca la API FastAPI. Para la demo Gradio: CMD ["python", "app.py"]
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
