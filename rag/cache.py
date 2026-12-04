"""Answer cache for demo mode.

Every real answer is stored here. With demo mode on, repeated questions are served
from the cache, so the recorded demo never lags or hits a rate limit. The cached
answers are real model outputs - warm them with `python -m rag.warm_cache`.
"""
from __future__ import annotations

import hashlib
import json
import threading

from . import config


class AnswerCache:
    def __init__(self, path=None):
        self.path = path or config.ANSWER_CACHE_FILE  # resolved at runtime so tests can redirect it
        self._lock = threading.Lock()
        self._data: dict = {}
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self._data = {}

    @staticmethod
    def key(*parts) -> str:
        norm = "|".join("" if p is None else " ".join(str(p).lower().split()) for p in parts)
        return hashlib.sha1(norm.encode()).hexdigest()

    def get(self, key: str):
        return self._data.get(key)

    def put(self, key: str, value: dict) -> None:
        with self._lock:
            self._data[key] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._data, ensure_ascii=False, indent=1), encoding="utf-8")
