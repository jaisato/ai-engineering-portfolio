"""Cliente de ejemplo del gateway. Lanza primero: uvicorn src.gateway:app --reload"""
import os

import requests

BASE = os.getenv("GATEWAY_URL", "http://localhost:8000")
_KEY = os.getenv("GATEWAY_API_KEY", "")
HEADERS = {"Authorization": f"Bearer {_KEY}"} if _KEY else {}

EXAMPLES = [
    {"prompt": "Clasifica el sentimiento de: 'Me encanta este producto'", "task_hint": "classify"},
    {"prompt": "Diseña la arquitectura de un sistema de recomendación a gran escala y razona los trade-offs."},
    {"prompt": "Clasifica el sentimiento de: 'Me encanta este producto!'", "task_hint": "classify"},  # casi-duplicado -> hit semántico
]

for ex in EXAMPLES:
    r = requests.post(f"{BASE}/v1/chat", json=ex, headers=HEADERS, timeout=120).json()
    print(f"\nPROMPT: {ex['prompt'][:60]}...")
    print(f"  modelo={r['model']} cached={r['cached']} coste=${r['cost_usd']} "
          f"ahorro=${r['saved_usd']} ({r['reason']})")

print("\n--- STATS ---")
print(requests.get(f"{BASE}/stats", headers=HEADERS, timeout=30).json())
