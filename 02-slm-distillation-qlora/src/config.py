"""Configuración del proyecto de destilación + fine-tuning QLoRA."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TRAIN_FILE = DATA / "train.jsonl"
TEST_FILE = DATA / "test.jsonl"

# --- Teacher (modelo frontera que genera los datos sintéticos) ---
TEACHER_PROVIDER = os.getenv("TEACHER_PROVIDER", "gemini")
TEACHER_MODEL = os.getenv("TEACHER_MODEL", "gemini-2.5-flash")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# --- Student (modelo pequeño a especializar) ---
# Alternativas que caben en 8 GB con QLoRA 4-bit: Qwen3-4B, Gemma-3-4B, Llama-3.2-3B.
STUDENT_MODEL = os.getenv("STUDENT_MODEL", "unsloth/Qwen3-4B-bnb-4bit")
MAX_SEQ_LEN = int(os.getenv("MAX_SEQ_LEN", "2048"))

# --- LoRA ---
LORA_RANK = int(os.getenv("LORA_RANK", "16"))
LORA_ALPHA = int(os.getenv("LORA_ALPHA", "16"))

# --- Entrenamiento ---
OUTPUT_DIR = ROOT / "outputs" / "qlora-invoice"
MERGED_DIR = ROOT / "outputs" / "merged-16bit"
GGUF_DIR = ROOT / "outputs" / "gguf"
EPOCHS = float(os.getenv("EPOCHS", "2"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "2"))
GRAD_ACCUM = int(os.getenv("GRAD_ACCUM", "4"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "2e-4"))

# --- Generación de datos ---
N_TRAIN = int(os.getenv("N_TRAIN", "300"))   # súbelo a 2000-10000 para calidad real
N_TEST = int(os.getenv("N_TEST", "60"))
