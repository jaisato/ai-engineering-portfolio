"""Configuración del analista de datos multi-agente."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
WORKDIR = ROOT / "runs"   # cada análisis crea su subcarpeta aislada

# --- LLM ---
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")

# --- Sandbox ---
SANDBOX_IMAGE = os.getenv("SANDBOX_IMAGE", "data-analyst-sandbox:latest")
SANDBOX_TIMEOUT = int(os.getenv("SANDBOX_TIMEOUT", "60"))      # segundos
SANDBOX_MEM = os.getenv("SANDBOX_MEM", "1g")                   # límite de memoria
SANDBOX_CPUS = os.getenv("SANDBOX_CPUS", "1.0")               # límite de CPU
SANDBOX_PIDS = int(os.getenv("SANDBOX_PIDS", "128"))          # límite de procesos (fork bombs)
# Ruta de WORKDIR vista por el daemon Docker. Cuando la app corre en un contenedor
# con el socket del host montado (docker-compose), los bind mounts se resuelven en
# el HOST, no dentro del contenedor de la app: hay que indicar dónde está `runs/`.
SANDBOX_HOST_WORKDIR = os.getenv("SANDBOX_HOST_WORKDIR", "")

# --- Agente ---
MAX_ITERATIONS = int(os.getenv("MAX_ITERATIONS", "3"))        # reintentos ante error

# --- Observabilidad (Langfuse, opcional) ---
LANGFUSE_ENABLED = os.getenv("LANGFUSE_ENABLED", "false").lower() == "true"
