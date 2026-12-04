"""AdmitWise RAG assistant (Person 3).

    from rag import get_assistant
    a = get_assistant()
    ans = a.ask("Can I work in Canada after my master's?", country="Canada")
    print(ans.answer, [c.url for c in ans.citations])
"""
from __future__ import annotations

_assistant = None


def get_assistant(use_cache: bool = False):
    global _assistant
    from .answer import Assistant

    if _assistant is None:
        _assistant = Assistant(use_cache=use_cache)
    _assistant.use_cache = use_cache
    return _assistant


__all__ = ["get_assistant"]
