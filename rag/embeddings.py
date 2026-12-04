"""Gemini embeddings with batching, retries and an on-disk cache.

The cache means re-running the index or the evaluation never re-embeds the same
text, which keeps you well inside the free tier.
"""
from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np

from . import config
from .llm import with_retry


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_queries(self, texts: list[str]) -> np.ndarray: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class GeminiEmbedder:
    def __init__(self, model: str | None = None, dim: int | None = None, cache_file=None):
        self.model = model or config.EMBED_MODEL
        self.dim = dim or config.EMBED_DIM
        self.cache_file = cache_file or config.EMBED_CACHE_FILE
        self._cache: dict[str, np.ndarray] = {}
        self._dirty = False
        if self.cache_file.exists():
            data = np.load(self.cache_file, allow_pickle=False)
            self._cache = {k: data[k] for k in data.files}

    def _key(self, text: str, task: str) -> str:
        return hashlib.sha1(f"{self.model}|{self.dim}|{task}|{text}".encode()).hexdigest()

    def _embed(self, texts: list[str], task: str) -> np.ndarray:
        from google.genai import types

        from .llm import client

        keys = [self._key(t, task) for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in self._cache]
        for start in range(0, len(missing), config.EMBED_BATCH):
            idx = missing[start : start + config.EMBED_BATCH]
            batch = [texts[i] for i in idx]

            def call(batch=batch):
                return client().models.embed_content(
                    model=self.model,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task, output_dimensionality=self.dim),
                )

            resp = with_retry(call)
            for i, emb in zip(idx, resp.embeddings):
                self._cache[keys[i]] = np.asarray(emb.values, dtype=np.float32)
            self._dirty = True
            print(f"    embedded {min(start + len(idx), len(missing))}/{len(missing)} new texts")
        self.save()
        return _normalize(np.vstack([self._cache[k] for k in keys])) if texts else np.zeros((0, self.dim), np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, "RETRIEVAL_QUERY")

    def save(self) -> None:
        if not self._dirty:
            return
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.cache_file, **self._cache)
        self._dirty = False
