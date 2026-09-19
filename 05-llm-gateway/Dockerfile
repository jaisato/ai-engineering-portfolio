FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
EXPOSE 8000
# El puerto se ajusta con $PORT en Cloud Run.
CMD ["sh", "-c", "uvicorn src.gateway:app --host 0.0.0.0 --port ${PORT:-8000}"]
