# Imagen de INFERENCIA en CPU para la demo (sirviendo el GGUF, p. ej. con Ollama/llama.cpp).
# El ENTRENAMIENTO NO se hace en esta imagen: requiere GPU (WSL2 local o L4 en la nube).
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
COPY requirements-infer.txt .
RUN pip install --no-cache-dir -r requirements-infer.txt
COPY . .
EXPOSE 7860
CMD ["python", "app.py"]
