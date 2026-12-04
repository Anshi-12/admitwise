"""Grounded answering with citations and abstention.

Pipeline for ask():
  1. hybrid retrieval (BM25 + dense, RRF)       -> CANDIDATES chunks
  2. rerank                                      -> TOP_K chunks
  3. Gemini answers ONLY from those numbered sources, citing [n] per claim,
     or returns ABSTAIN when the sources don't support an answer
  4. post-check: invalid citation numbers are dropped; an answer with no valid
     citation is turned into an abstention (no unsupported answers reach the UI)
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

from . import config
from .index import HybridIndex, Hit
from .rerank import rerank

ANSWER_SYSTEM = f"""You are AdmitWise, an assistant that helps international students with
admissions and visa questions. Follow these rules strictly:
1. Use ONLY the numbered sources provided. Never use outside knowledge.
2. Put a citation like [1] or [2][3] at the end of every sentence that states a fact.
3. If the sources do not contain the answer, reply with exactly: {config.ABSTAIN_TOKEN}
4. If the sources only partly answer, answer that part and say what is not covered.
5. Be concise (at most 6 sentences or a short list). Plain language, no legal advice tone.
6. Rules change often: when a source states a condition or limit, keep the condition."""

EXPLAIN_SYSTEM = f"""You explain to an international student why a graduate program appears
in their recommendations. Use ONLY the profile, the recommender's score breakdown and the
numbered sources. Cite facts from sources with [n]. Do not invent rankings, fees or dates.
If no source is relevant, explain using the profile and score breakdown only, without citations.
Write 3-5 sentences."""

_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\-*])")


@dataclass
class Citation:
    n: int
    title: str
    url: str
    country: str
    snippet: str


@dataclass
class Answer:
    question: str
    answer: str
    abstained: bool
    citations: list[Citation] = field(default_factory=list)
    uncited_sentences: int = 0
    retrieved: list[dict] = field(default_factory=list)  # for the debug panel / evaluation
    from_cache: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Answer":
        d = dict(d)
        d["citations"] = [Citation(**c) for c in d.get("citations", [])]
        return cls(**d)


def format_sources(hits: list[Hit]) -> str:
    parts = []
    for i, h in enumerate(hits, 1):
        c = h.chunk
        parts.append(f"[{i}] {c.get('title', '')} ({c.get('url', '')})\n{c['text']}")
    return "\n\n".join(parts)


def parse_citations(text: str) -> list[int]:
    nums: list[int] = []
    for m in _CITE.finditer(text):
        for n in m.group(1).split(","):
            n = int(n.strip())
            if n not in nums:
                nums.append(n)
    return nums


def check_grounding(text: str, n_sources: int) -> tuple[str, list[int], int]:
    """Drop citations that point at non-existent sources; count sentences with no citation.

    Returns (cleaned_text, valid_citation_numbers, uncited_sentence_count).
    """
    def fix(m: re.Match) -> str:
        keep = [n for n in (int(x.strip()) for x in m.group(1).split(",")) if 1 <= n <= n_sources]
        return "[" + ", ".join(map(str, keep)) + "]" if keep else ""

    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", _CITE.sub(fix, text)).strip()
    valid = [n for n in parse_citations(cleaned) if 1 <= n <= n_sources]
    sentences = [s for s in _SENT.split(cleaned) if len(s.strip()) > 12]
    uncited = sum(1 for s in sentences if not _CITE.search(s) and not s.strip().endswith(":"))
    return cleaned, valid, uncited


def _hits_debug(hits: list[Hit]) -> list[dict]:
    return [
        {"rank": h.rank, "score": round(h.score, 4), "stage": h.source, "chunk_id": h.chunk["chunk_id"],
         "title": h.chunk.get("title", ""), "url": h.chunk.get("url", ""), "heading": h.chunk.get("heading", ""),
         "text": h.chunk["text"][:400]}
        for h in hits
    ]


class Assistant:
    """Entry point used by the app and the evaluation."""

    def __init__(self, index: HybridIndex | None = None, use_cache: bool = False):
        if index is None:
            from .embeddings import GeminiEmbedder

            index = HybridIndex.load(GeminiEmbedder())
        self.index = index
        self.use_cache = use_cache
        from .cache import AnswerCache

        self.cache = AnswerCache()

    # ---- retrieval only (used by evaluation) ----------------------------
    def retrieve(self, question: str, *, country: str | None = None, program_id: str | None = None,
                 topics: list[str] | None = None, reranker: str | None = None) -> list[Hit]:
        cands = self.index.search_hybrid(question, k=config.CANDIDATES, country=country,
                                         program_id=program_id, topics=topics)
        return rerank(question, cands, top_k=config.TOP_K, backend=reranker)

    # ---- ask -------------------------------------------------------------
    def ask(self, question: str, *, country: str | None = None, program_id: str | None = None,
            reranker: str | None = None) -> Answer:
        key = self.cache.key("ask", question, country, program_id)
        if self.use_cache and (cached := self.cache.get(key)):
            a = Answer.from_dict(cached)
            a.from_cache = True
            return a

        from .llm import generate

        hits = self.retrieve(question, country=country, program_id=program_id, reranker=reranker)
        if not hits:
            return Answer(question, config.ABSTAIN_MESSAGE, True, retrieved=[])
        prompt = f"Sources:\n\n{format_sources(hits)}\n\nQuestion: {question}\n\nAnswer:"
        raw = generate(prompt, system=ANSWER_SYSTEM, max_tokens=700).strip()
        ans = self._finalize(question, raw, hits)
        self.cache.put(key, ans.to_dict())
        return ans

    def _finalize(self, question: str, raw: str, hits: list[Hit]) -> Answer:
        if not raw or raw.strip().upper().startswith(config.ABSTAIN_TOKEN):
            return Answer(question, config.ABSTAIN_MESSAGE, True, retrieved=_hits_debug(hits))
        cleaned, valid, uncited = check_grounding(raw, len(hits))
        if not valid:  # nothing in the answer is tied to a source -> refuse rather than risk a guess
            return Answer(question, config.ABSTAIN_MESSAGE, True, uncited_sentences=uncited,
                          retrieved=_hits_debug(hits))
        cites = []
        for n in valid:
            c = hits[n - 1].chunk
            cites.append(Citation(n, c.get("title", ""), c.get("url", ""), c.get("country", ""), c["text"][:300]))
        return Answer(question, cleaned, False, cites, uncited, _hits_debug(hits))

    # ---- explain a recommendation ---------------------------------------
    def explain(self, program: dict, profile: dict, shortlist_entry: dict | None = None) -> Answer:
        """Why does `program` fit `profile`? Grounded in the program's page and its country's visa pages."""
        pid = str(program.get("program_id", ""))
        key = self.cache.key("explain", pid, json.dumps(profile, sort_keys=True), json.dumps(shortlist_entry or {}, sort_keys=True))
        if self.use_cache and (cached := self.cache.get(key)):
            a = Answer.from_dict(cached)
            a.from_cache = True
            return a

        from .llm import generate

        name = f"{program.get('program_name', '')} at {program.get('university', '')}".strip()
        q = f"{name}: admission requirements, curriculum and research areas related to {profile.get('interests', '')}"
        hits = []
        if pid:
            hits += self.retrieve(q, program_id=pid, reranker="none")[:3]
        country = program.get("country") or None
        hits += self.retrieve(f"working after graduation in {country}", country=country,
                              topics=["post_study_work"], reranker="none")[:2]
        prof = {k: profile.get(k) for k in ("field", "degree", "gpa", "budget_usd", "countries", "interests")}
        prompt = (
            f"Student profile: {json.dumps(prof)}\n"
            f"Program: {json.dumps({k: program.get(k) for k in program if k != 'description'})}\n"
            f"Recommender output: {json.dumps(shortlist_entry or {})}\n\n"
            f"Sources:\n\n{format_sources(hits) if hits else '(none)'}\n\n"
            "Explain why this program was recommended:"
        )
        raw = generate(prompt, system=EXPLAIN_SYSTEM, temperature=0.2, max_tokens=500).strip()
        cleaned, valid, uncited = check_grounding(raw, len(hits))
        cites = [Citation(n, hits[n - 1].chunk.get("title", ""), hits[n - 1].chunk.get("url", ""),
                          hits[n - 1].chunk.get("country", ""), hits[n - 1].chunk["text"][:300]) for n in valid]
        ans = Answer(f"Why {name}?", cleaned, False, cites, uncited, _hits_debug(hits))
        self.cache.put(key, ans.to_dict())
        return ans
