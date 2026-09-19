# Demo. Por defecto usa el backend Gemini (no requiere GPU en el contenedor).
# Para el VLM local con GPU: usa una base CUDA y `docker run --gpus all` (ver README).
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
# Para una demo solo-Gemini basta un subconjunto ligero:
RUN pip install --no-cache-dir google-genai pydantic gradio python-dotenv pillow
COPY . .
ENV VLM_BACKEND=gemini
EXPOSE 7860
CMD ["python", "app.py"]
