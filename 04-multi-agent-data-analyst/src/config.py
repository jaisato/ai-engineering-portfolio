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

# --- Agente ---
MAX_ITERATIONS = int(os.getenv("MAX_ITERATIONS", "3"))        # reintentos ante error

# --- Observabilidad (Langfuse, opcional) ---
LANGFUSE_ENABLED = os.getenv("LANGFUSE_ENABLED", "false").lower() == "true"
