"""Second-stage reranking of the fused candidates.

Backends (RAG_RERANKER):
  llm            - Gemini grades every candidate 0-3 for the query in ONE call (default; no extra installs)
  cross-encoder  - local sentence-transformers cross-encoder (pip install sentence-transformers)
  none           - keep the hybrid order
"""
from __future__ import annotations

from . import config
from .index import Hit

_cross_encoder = None

RERANK_SYSTEM = (
    "You grade search results for a student-visa and university-admissions assistant. "
    "For each passage, score how directly it helps answer the question: "
    "3 = directly answers it, 2 = clearly relevant detail, 1 = same topic but not useful, 0 = unrelated. "
    "Judge only by the passage text. Return JSON."
)


def rerank(query: str, hits: list[Hit], top_k: int = config.TOP_K, backend: str | None = None) -> list[Hit]:
    backend = (backend or config.RERANKER).lower()
    if not hits or backend == "none":
        return hits[:top_k]
    if backend == "cross-encoder":
        return _rerank_cross_encoder(query, hits, top_k)
    return _rerank_llm(query, hits, top_k)


def _rerank_llm(query: str, hits: list[Hit], top_k: int) -> list[Hit]:
    from .llm import generate_json

    passages = "\n\n".join(
        f"[{i}] {h.chunk['text'][:700]}" for i, h in enumerate(hits)
    )
    prompt = (
        f"Question: {query}\n\nPassages:\n{passages}\n\n"
        'Return {"scores": [{"id": <passage number>, "score": <0-3>}, ...]} covering every passage.'
    )
    try:
        data = generate_json(prompt, system=RERANK_SYSTEM, max_tokens=800)
        scores = {int(s["id"]): float(s["score"]) for s in data.get("scores", [])}
    except Exception as e:  # noqa: BLE001 - reranking must never break answering
        print(f"[rerank] falling back to hybrid order: {e}")
        return hits[:top_k]
    # Sort by grade, ties keep the hybrid order (stable sort on original rank).
    order = sorted(range(len(hits)), key=lambda i: (-scores.get(i, 0.0), i))
    out = []
    for r, i in enumerate(order[:top_k]):
        h = hits[i]
        out.append(Hit(h.chunk, scores.get(i, 0.0), r + 1, "rerank"))
    return out


def _rerank_cross_encoder(query: str, hits: list[Hit], top_k: int) -> list[Hit]:
    global _cross_encoder
    if _cross_encoder is None:
        from sentence_transformers import CrossEncoder

        _cross_encoder = CrossEncoder(config.CROSS_ENCODER_MODEL)
    scores = _cross_encoder.predict([(query, h.chunk["text"]) for h in hits])
    order = sorted(range(len(hits)), key=lambda i: -float(scores[i]))
    return [Hit(hits[i].chunk, float(scores[i]), r + 1, "rerank") for r, i in enumerate(order[:top_k])]
