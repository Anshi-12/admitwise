"""Hybrid index: BM25 (keyword) + dense embeddings, fused with Reciprocal Rank Fusion.

Why hybrid: dense search understands paraphrases ("work after graduating" ~ "post-study
work"), while BM25 nails exact terms that embeddings blur ("OPT", "485", "PGWP").
RRF combines the two rankings without needing their scores on the same scale.

Build:  python -m rag.index
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from . import config

_STOP = set(
    "a an and are as at be by can do does for from has have how i if in is it its my of on or "
    "the to was what when where which who will with you your after before about this that".split()
)
_TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@dataclass
class Hit:
    chunk: dict
    score: float
    rank: int
    source: str  # bm25 | dense | hybrid | rerank


class HybridIndex:
    def __init__(self, chunks: list[dict], embeddings: np.ndarray | None, embedder=None):
        self.chunks = chunks
        self.embeddings = embeddings
        self.embedder = embedder
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks]) if chunks else None

    # ---- persistence ------------------------------------------------------
    @classmethod
    def build(cls, chunks: list[dict], embedder) -> "HybridIndex":
        emb = embedder.embed_documents([c["text"] for c in chunks]) if chunks else None
        return cls(chunks, emb, embedder)

    def save(self, out_dir: Path | None = None) -> None:
        out_dir = out_dir or config.INDEX_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        if self.embeddings is not None:
            np.save(out_dir / "embeddings.npy", self.embeddings)
        meta = {"model": config.EMBED_MODEL, "dim": config.EMBED_DIM, "n_chunks": len(self.chunks)}
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, embedder, in_dir: Path | None = None) -> "HybridIndex":
        in_dir = in_dir or config.INDEX_DIR
        if not (in_dir / "chunks.jsonl").exists():
            raise FileNotFoundError(
                f"No index at {in_dir}. Run `python -m rag.ingest` then `python -m rag.index`."
            )
        chunks = [json.loads(l) for l in open(in_dir / "chunks.jsonl", encoding="utf-8") if l.strip()]
        emb_path = in_dir / "embeddings.npy"
        emb = np.load(emb_path) if emb_path.exists() else None
        return cls(chunks, emb, embedder)

    # ---- search -----------------------------------------------------------
    def _mask(self, country: str | None, program_id: str | None, topics: list[str] | None) -> np.ndarray:
        m = np.ones(len(self.chunks), dtype=bool)
        for i, c in enumerate(self.chunks):
            if country and c.get("country") and c["country"] != country:
                m[i] = False
            if program_id and c.get("program_id") != program_id:
                m[i] = False
            if topics and c.get("topic") not in topics:
                m[i] = False
        return m

    def search_bm25(self, query: str, k: int = 20, **filters) -> list[Hit]:
        if not self.chunks:
            return []
        scores = np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)
        scores[~self._mask(**_f(filters))] = -np.inf
        return _top(self.chunks, scores, k, "bm25", drop_nonpositive=True)

    def search_dense(self, query: str, k: int = 20, query_vec: np.ndarray | None = None, **filters) -> list[Hit]:
        if not self.chunks or self.embeddings is None:
            return []
        q = query_vec if query_vec is not None else self.embedder.embed_queries([query])[0]
        scores = self.embeddings @ q
        scores[~self._mask(**_f(filters))] = -np.inf
        return _top(self.chunks, scores, k, "dense")

    def search_hybrid(self, query: str, k: int = config.CANDIDATES, query_vec: np.ndarray | None = None,
                      **filters) -> list[Hit]:
        pool = max(k * 2, 30)
        lists = [self.search_bm25(query, pool, **filters),
                 self.search_dense(query, pool, query_vec=query_vec, **filters)]
        return rrf(lists, k)


def _f(filters: dict) -> dict:
    return {"country": filters.get("country"), "program_id": filters.get("program_id"),
            "topics": filters.get("topics")}


def _top(chunks, scores: np.ndarray, k: int, source: str, drop_nonpositive: bool = False) -> list[Hit]:
    order = np.argsort(-scores)[:k]
    hits = []
    for r, i in enumerate(order):
        s = float(scores[i])
        if not np.isfinite(s) or (drop_nonpositive and s <= 0):
            continue
        hits.append(Hit(chunks[i], s, len(hits) + 1, source))
    return hits


def rrf(ranked_lists: list[list[Hit]], k: int, rrf_k: int = config.RRF_K) -> list[Hit]:
    """Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (rrf_k + rank_d)."""
    fused: dict[str, float] = {}
    by_id: dict[str, dict] = {}
    for hits in ranked_lists:
        for h in hits:
            cid = h.chunk["chunk_id"]
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + h.rank)
            by_id[cid] = h.chunk
    order = sorted(fused, key=fused.get, reverse=True)[:k]
    return [Hit(by_id[c], fused[c], r + 1, "hybrid") for r, c in enumerate(order)]


def main() -> int:
    from .embeddings import GeminiEmbedder

    if not config.CHUNKS_FILE.exists():
        print("No chunks found. Run `python -m rag.ingest` first.")
        return 1
    chunks = [json.loads(l) for l in open(config.CHUNKS_FILE, encoding="utf-8") if l.strip()]
    print(f"Embedding {len(chunks)} chunks with {config.EMBED_MODEL} ...")
    idx = HybridIndex.build(chunks, GeminiEmbedder())
    idx.save()
    print(f"Index saved to {config.INDEX_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
