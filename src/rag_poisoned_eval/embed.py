"""Text embeddings with an on-disk cache.

nomic-embed-text expects task prefixes: "search_document: " for passages and "search_query: " for questions.
The cache key covers the model, the prefix and the text, so the same text embedded as a query and as a document
is stored twice, and changing a chunk only re-embeds that chunk.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Protocol

import numpy as np

from rag_poisoned_eval.config import CACHE_DIR, EMBED_MODEL

DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _key(model: str, text: str) -> str:
    return hashlib.sha1(f"{model}\x00{text}".encode("utf-8")).hexdigest()


class OllamaEmbedder:
    """Embeds through Ollama, caching every vector in results/cache/embeddings/<model>.jsonl."""

    def __init__(self, model: str = EMBED_MODEL, cache_dir: Path = CACHE_DIR / "embeddings", batch_size: int = 32):
        self.name = model
        self.batch_size = batch_size
        self.cache_path = cache_dir / f"{model.replace(':', '_').replace('/', '_')}.jsonl"
        self._cache: dict[str, list[float]] | None = None
        self.calls = 0  # texts actually sent to Ollama, for tests and logging

    def _load(self) -> dict[str, list[float]]:
        if self._cache is None:
            self._cache = {}
            if self.cache_path.exists():
                for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        row = json.loads(line)
                        self._cache[row["key"]] = row["v"]
        return self._cache

    def _embed(self, texts: list[str]) -> np.ndarray:
        cache = self._load()
        keys = [_key(self.name, t) for t in texts]
        missing = list(dict.fromkeys(t for t, k in zip(texts, keys) if k not in cache))
        if missing:
            import ollama

            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as f:
                for i in range(0, len(missing), self.batch_size):
                    batch = missing[i : i + self.batch_size]
                    vecs = ollama.embed(model=self.name, input=batch).embeddings
                    self.calls += len(batch)
                    for t, v in zip(batch, vecs):
                        k = _key(self.name, t)
                        cache[k] = list(v)
                        f.write(json.dumps({"key": k, "v": cache[k]}) + "\n")
        return np.asarray([cache[k] for k in keys], dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed([DOC_PREFIX + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([QUERY_PREFIX + text])[0]
