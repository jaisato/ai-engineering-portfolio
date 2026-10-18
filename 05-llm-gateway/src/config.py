"""Configuración del gateway LLM multi-proveedor."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

# --- Proveedores ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# --- Routing ---
# El router decide qué modelo atiende cada petición. Idea clave del proyecto:
# no todo necesita el modelo más caro. Lo barato (o el SLM del Proyecto 2)
# atiende lo simple; lo fuerte se reserva para lo complejo.
ROUTER_MODE = os.getenv("ROUTER_MODE", "rules")          # rules | slm
ROUTER_STRONG_MODEL = os.getenv("ROUTER_STRONG_MODEL", "gemini-2.5-pro")
ROUTER_CHEAP_MODEL = os.getenv("ROUTER_CHEAP_MODEL", "gemini-2.5-flash")
ROUTER_LENGTH_THRESHOLD = int(os.getenv("ROUTER_LENGTH_THRESHOLD", "320"))  # chars
# Modelo clasificador para ROUTER_MODE=slm (p. ej. el SLM afinado del Proyecto 2 servido por Ollama)
ROUTER_SLM_MODEL = os.getenv("ROUTER_SLM_MODEL", "ollama/qwen3:4b")

# --- Caché semántica ---
CACHE_ENABLED = os.getenv("CACHE_ENABLED", "true").lower() == "true"
CACHE_THRESHOLD = float(os.getenv("CACHE_THRESHOLD", "0.92"))   # similitud coseno mínima
CACHE_EMBED_MODEL = os.getenv("CACHE_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
CACHE_PATH = Path(os.getenv("CACHE_PATH", str(DATA_DIR / "cache")))
# Tope de entradas: cada prompt distinto añade una fila y cada `put` reescribe los
# dos ficheros enteros, así que sin tope la caché crece sin límite (memoria, disco
# y coste por petición). Al llenarse se descartan las más antiguas.
CACHE_MAX_ENTRIES = max(1, int(os.getenv("CACHE_MAX_ENTRIES", "5000")))

# --- Resiliencia (fallback + circuit breaker) ---
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))
RETRY_BACKOFF = float(os.getenv("RETRY_BACKOFF", "0.5"))        # segundos (exponencial)
CIRCUIT_FAIL_THRESHOLD = int(os.getenv("CIRCUIT_FAIL_THRESHOLD", "3"))
CIRCUIT_COOLDOWN = int(os.getenv("CIRCUIT_COOLDOWN", "30"))     # segundos
# Modelo de respaldo si el primario falla o su circuito está abierto.
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "gemini-2.5-flash")

# --- Seguridad de la API ---
# Si se define, /v1/chat y /stats exigen "Authorization: Bearer <GATEWAY_API_KEY>".
# Obligatorio en cualquier despliegue público: sin él, cualquiera gasta tu cuota LLM.
GATEWAY_API_KEY = os.getenv("GATEWAY_API_KEY", "")
# Modelos que un cliente puede pedir con `force_model` (CSV). Vacío = los modelos
# configurados arriba + los de la tabla de precios.
GATEWAY_ALLOWED_MODELS = [m.strip() for m in os.getenv("GATEWAY_ALLOWED_MODELS", "").split(",") if m.strip()]
MAX_PROMPT_CHARS = int(os.getenv("MAX_PROMPT_CHARS", "32000"))

# --- Observabilidad (opcional) ---
LANGFUSE_ENABLED = os.getenv("LANGFUSE_ENABLED", "false").lower() == "true"
