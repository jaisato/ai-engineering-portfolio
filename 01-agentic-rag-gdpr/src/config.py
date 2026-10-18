"""Configuración central del proyecto. Todo se parametriza por variables de entorno."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
CHUNK_STORE = ROOT / "data" / "chunks.jsonl"  # chunks persistidos (para BM25)

# --- Qdrant ---
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "gdpr")

# --- Embeddings ---
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
EMBED_DIM = 1024  # dimensión del vector denso de BGE-M3

# --- Reranker ---
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")

# --- Chunking ---
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1100"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "180"))

# --- Recuperación ---
DENSE_TOP_K = int(os.getenv("DENSE_TOP_K", "20"))
SPARSE_TOP_K = int(os.getenv("SPARSE_TOP_K", "20"))
RRF_K = int(os.getenv("RRF_K", "60"))          # constante de Reciprocal Rank Fusion
RERANK_TOP_N = int(os.getenv("RERANK_TOP_N", "5"))  # contexto final que ve el LLM

# --- Agente ---
MAX_REFINE_ATTEMPTS = int(os.getenv("MAX_REFINE_ATTEMPTS", "2"))

# --- LLM ---
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")  # gemini | ollama
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# --- Seguridad de la API ---
# Si se define, /ask exige "Authorization: Bearer <RAG_API_KEY>" (como el
# GATEWAY_API_KEY del Proyecto 5). Obligatorio en cualquier despliegue público
# (el Cloud Run de deploy/ es --allow-unauthenticated): cada pregunta del modo
# agéntico dispara varias llamadas al LLM con tu cuota.
RAG_API_KEY = os.getenv("RAG_API_KEY", "")
MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "2000"))
