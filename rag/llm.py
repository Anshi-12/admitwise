"""Thin Gemini wrapper: pacing for the free tier, retries on rate limits, JSON helper."""
from __future__ import annotations

import json
import re
import threading
import time
from typing import Any

from . import config

_client = None
_lock = threading.Lock()
_last_call = [0.0]


def client():
    global _client
    if _client is None:
        from google import genai

        _client = genai.Client(api_key=config.require_key())
    return _client


def _pace() -> None:
    if config.LLM_RPM <= 0:
        return
    gap = 60.0 / config.LLM_RPM
    with _lock:
        wait = _last_call[0] + gap - time.time()
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()


def _is_rate_limit(e: Exception) -> bool:
    s = str(e).lower()
    return "429" in s or "resource_exhausted" in s or "rate" in s and "limit" in s


def with_retry(fn, *, attempts: int = 5, base: float = 4.0):
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            transient = _is_rate_limit(e) or "503" in str(e) or "unavailable" in str(e).lower()
            if not transient or i == attempts - 1:
                raise
            time.sleep(base * (2**i))


def generate(prompt: str, *, system: str | None = None, temperature: float = 0.0,
             json_mode: bool = False, max_tokens: int = 1024) -> str:
    from google.genai import types

    cfg = types.GenerateContentConfig(
        system_instruction=system,
        temperature=temperature,
        max_output_tokens=max_tokens,
        response_mime_type="application/json" if json_mode else None,
    )

    def call():
        _pace()
        resp = client().models.generate_content(model=config.LLM_MODEL, contents=prompt, config=cfg)
        return resp.text or ""

    return with_retry(call)


def generate_json(prompt: str, *, system: str | None = None, max_tokens: int = 1024) -> Any:
    raw = generate(prompt, system=system, json_mode=True, max_tokens=max_tokens)
    return parse_json(raw)


def parse_json(raw: str) -> Any:
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"(\{.*\}|\[.*\])", raw, re.S)
        if m:
            return json.loads(m.group(1))
        raise
