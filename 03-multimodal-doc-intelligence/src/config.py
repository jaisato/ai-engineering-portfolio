"""Configuración del sistema de inteligencia documental multimodal."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# Backend de extracción: gemini (frontera, nube) | local (VLM en tu GPU)
BACKEND = os.getenv("VLM_BACKEND", "gemini")

# --- Gemini (multimodal) ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")  # acepta imágenes

# --- VLM local ---
# Cabe en 8 GB en 4-bit: Qwen2.5-VL-3B, Gemma-3-4B (multimodal), Moondream.
LOCAL_VLM = os.getenv("LOCAL_VLM", "Qwen/Qwen2.5-VL-3B-Instruct")
LOAD_IN_4BIT = os.getenv("LOAD_IN_4BIT", "true").lower() == "true"
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "768"))
