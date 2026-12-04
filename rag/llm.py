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
            wait = base * (2**i)
            print(f"    [llm] rate limited, retrying in {wait:.0f}s ({i + 1}/{attempts - 1})", flush=True)
            time.sleep(wait)


_thinking_ok = [True]  # flips off if the model rejects a thinking setting


def generate(prompt: str, *, system: str | None = None, temperature: float = 0.0,
             json_mode: bool = False, max_tokens: int = 1024) -> str:
    """Newer Gemini models "think" before answering, and thinking tokens count against
    max_output_tokens. Keep thinking low and leave headroom so the visible answer
    (or JSON) is never cut off."""
    from google.genai import types

    def make_cfg(with_thinking: bool):
        kw = dict(
            system_instruction=system,
            temperature=temperature,
            max_output_tokens=max(max_tokens, 1024) * 4,
            response_mime_type="application/json" if json_mode else None,
        )
        if with_thinking:
            kw["thinking_config"] = types.ThinkingConfig(thinking_level="low")
        return types.GenerateContentConfig(**kw)

    def call():
        _pace()
        try:
            resp = client().models.generate_content(
                model=config.LLM_MODEL, contents=prompt, config=make_cfg(_thinking_ok[0]))
        except Exception as e:  # noqa: BLE001
            msg = str(e).lower()
            if _thinking_ok[0] and "thinking" in msg and ("400" in msg or "invalid" in msg):
                _thinking_ok[0] = False
                resp = client().models.generate_content(
                    model=config.LLM_MODEL, contents=prompt, config=make_cfg(False))
            else:
                raise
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
