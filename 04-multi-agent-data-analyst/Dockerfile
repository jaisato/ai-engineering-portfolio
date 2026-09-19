# Imagen de la APP/orquestador (Gradio + LangGraph).
# Necesita hablar con el daemon Docker del host para lanzar el sandbox, por eso
# en docker-compose se monta /var/run/docker.sock (ver nota de seguridad en README).
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
EXPOSE 7860
CMD ["python", "app.py"]
