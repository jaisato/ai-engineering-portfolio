"""Semantic response cache with synchronized updates and validated persistence."""
from __future__ import annotations

import json
import os
import tempfile
import threading

import numpy as np

from src import config


class SemanticCache:
    def __init__(self) -> None:
        self.enabled = config.CACHE_ENABLED
        self.threshold = config.CACHE_THRESHOLD
        self.max_entries = config.CACHE_MAX_ENTRIES
        self._model = None
        self._embeddings: np.ndarray | None = None
        self._entries: list[dict] = []
        self._lock = threading.RLock()
        self._jsonl = config.CACHE_PATH / "entries.jsonl"
        self._npy = config.CACHE_PATH / "embeddings.npy"
        if self.enabled:
            config.CACHE_PATH.mkdir(parents=True, exist_ok=True)
            self._load()

    def _get_model(self):
        # Doble comprobación bajo el RLock: `_embed()` corre fuera del lock de la
        # caché, así que sin esto las primeras peticiones simultáneas cargaban cada
        # una su propio modelo ONNX (y competían por descargarlo).
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed import TextEmbedding

                    self._model = TextEmbedding(model_name=config.CACHE_EMBED_MODEL)
        return self._model

    def _embed(self, text: str) -> np.ndarray:
        vec = np.asarray(next(iter(self._get_model().embed([text]))), dtype=np.float32)
        if vec.ndim != 1 or not np.all(np.isfinite(vec)):
            raise ValueError("Invalid cache embedding")
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def _load(self) -> None:
        if not self._jsonl.exists() or not self._npy.exists():
            return
        try:
            entries = [json.loads(line) for line in self._jsonl.read_text("utf-8").splitlines() if line]
            embeddings = np.load(self._npy, allow_pickle=False)
            if embeddings.ndim != 2 or len(entries) != len(embeddings) or not np.all(np.isfinite(embeddings)):
                raise ValueError("Inconsistent cache files")
            for entry in entries:
                if not isinstance(entry, dict) or not all(
                    isinstance(entry.get(key), str) for key in ("prompt", "response", "model")
                ) or not isinstance(entry.get("context", ""), str):
                    raise ValueError("Invalid cache entry")
            # Una caché escrita con un tope mayor se recorta al cargarla.
            self._entries = entries[-self.max_entries:]
            self._embeddings = embeddings[-self.max_entries:]
        except (OSError, ValueError, TypeError):
            self._entries, self._embeddings = [], None

    def _persist(self) -> None:
        # Stage both files before replacing either; row-count validation detects
        # an interrupted append between replacements on the next startup.
        paths = []
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self._jsonl.parent, delete=False) as handle:
                paths.append(handle.name)
                for entry in self._entries:
                    handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
            with tempfile.NamedTemporaryFile(mode="wb", dir=self._npy.parent, delete=False) as handle:
                paths.append(handle.name)
                np.save(handle, self._embeddings, allow_pickle=False)
            os.replace(paths[0], self._jsonl)
            os.replace(paths[1], self._npy)
        finally:
            for path in paths:
                if os.path.exists(path):
                    os.unlink(path)

    def get(self, prompt: str, *, context: str = "") -> dict | None:
        if not self.enabled:
            return None
        with self._lock:
            if self._embeddings is None or not any(e.get("context", "") == context for e in self._entries):
                return None
        # El embedding (inferencia ONNX, decenas de ms) se calcula fuera del lock:
        # dentro, todas las peticiones del pool quedaban en fila detrás de él.
        query = self._embed(prompt)
        with self._lock:
            if self._embeddings is None:
                return None
            eligible = [i for i, entry in enumerate(self._entries) if entry.get("context", "") == context]
            if not eligible:
                return None
            if query.shape[0] != self._embeddings.shape[1]:
                self._entries, self._embeddings = [], None
                return None
            similarities = self._embeddings[eligible] @ query
            match = int(np.argmax(similarities))
            if float(similarities[match]) >= self.threshold:
                hit = dict(self._entries[eligible[match]])
                hit["similarity"] = float(similarities[match])
                return hit
            return None

    def put(self, prompt: str, response: str, model: str, *, context: str = "") -> None:
        if not self.enabled:
            return
        vector = self._embed(prompt).reshape(1, -1)
        with self._lock:
            if self._embeddings is not None and vector.shape[1] != self._embeddings.shape[1]:
                self._entries, self._embeddings = [], None
            self._embeddings = vector if self._embeddings is None else np.vstack([self._embeddings, vector])
            self._entries.append({"prompt": prompt, "response": response, "model": model, "context": context})
            if len(self._entries) > self.max_entries:
                # FIFO: fuera las más antiguas, en las dos estructuras a la vez.
                self._entries = self._entries[-self.max_entries:]
                self._embeddings = self._embeddings[-self.max_entries:]
            self._persist()
