"""Offline tests: no network, no API key. A tiny bag-of-words embedder stands in for Gemini."""
from __future__ import annotations

import json

import numpy as np
import pytest

from rag.answer import Answer, Assistant, check_grounding, parse_citations
from rag.chunking import chunk_document
from rag.eval.run_eval import is_gold, retrieval_metrics
from rag.index import Hit, HybridIndex, rrf, tokenize


class BowEmbedder:
    """Deterministic test embedder: hashed bag of words."""

    dim = 256

    def _vec(self, t: str) -> np.ndarray:
        v = np.zeros(self.dim, np.float32)
        for tok in tokenize(t):
            v[hash(tok) % self.dim] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts):
        return np.vstack([self._vec(t) for t in texts])

    embed_queries = embed_documents


DOCS = [
    {"doc_id": "uk", "url": "https://www.gov.uk/graduate-visa", "title": "Graduate visa", "country": "UK",
     "topic": "post_study_work",
     "text": "# Overview\n\nA Graduate visa gives you permission to stay in the UK after completing an eligible course.\n\n"
             "# Eligibility\n\nYou must be in the UK when you apply. You cannot extend a Graduate visa."},
    {"doc_id": "ca", "url": "https://www.canada.ca/en/immigration-refugees-citizenship/services/study-canada/work/after-graduation/about.html",
     "title": "About the PGWP", "country": "Canada", "topic": "post_study_work",
     "text": "# About\n\nThe post-graduation work permit (PGWP) allows graduates of eligible institutions to work in Canada."},
    {"doc_id": "au", "url": "https://immi.homeaffairs.gov.au/visas/getting-a-visa/visa-listing/temporary-graduate-485",
     "title": "Temporary Graduate visa 485", "country": "Australia", "topic": "post_study_work",
     "text": "# Streams\n\nThe subclass 485 visa has the Post-Higher Education Work stream and the Post-Vocational Education Work stream."},
]


@pytest.fixture()
def index():
    chunks = [c.to_dict() for d in DOCS for c in chunk_document(d, max_chars=300, min_chars=10)]
    return HybridIndex.build(chunks, BowEmbedder())


def test_chunks_keep_heading_and_metadata():
    chunks = chunk_document(DOCS[0], max_chars=300, min_chars=10)
    assert chunks, "should produce chunks"
    assert all(c.meta["url"] == DOCS[0]["url"] for c in chunks)
    assert any("Eligibility" in c.heading for c in chunks)
    assert all(c.text.startswith("Graduate visa") for c in chunks)


def test_long_block_is_split():
    doc = {"doc_id": "x", "title": "T", "text": ("This is a sentence about visas. " * 200)}
    chunks = chunk_document(doc, max_chars=500, min_chars=50)
    assert len(chunks) > 3
    assert all(len(c.text) < 600 for c in chunks)


def test_bm25_finds_exact_term(index):
    hits = index.search_bm25("subclass 485 streams", 3)
    assert hits[0].chunk["country"] == "Australia"


def test_country_filter(index):
    hits = index.search_hybrid("work after graduation", k=5, country="Canada")
    assert hits and all(h.chunk["country"] == "Canada" for h in hits)


def test_rrf_rewards_agreement():
    a = {"chunk_id": "a"}
    b = {"chunk_id": "b"}
    c = {"chunk_id": "c"}
    fused = rrf([[Hit(a, 1, 1, "bm25"), Hit(b, 1, 2, "bm25")], [Hit(b, 1, 1, "dense"), Hit(c, 1, 2, "dense")]], k=3)
    assert fused[0].chunk["chunk_id"] == "b"  # ranked by both lists


def test_grounding_drops_bad_citations():
    text = "You can stay after your course [1]. You cannot extend it [7]. It is open to graduates [1, 9]."
    cleaned, valid, uncited = check_grounding(text, n_sources=2)
    assert valid == [1]
    assert "[7]" not in cleaned and "[1]" in cleaned
    assert uncited == 1


def test_parse_citations_handles_lists():
    assert parse_citations("A [2][3]. B [1, 2].") == [2, 3, 1]


def test_uncited_answer_becomes_abstention(index, tmp_path, monkeypatch):
    from rag import cache as cache_mod
    monkeypatch.setattr(cache_mod.config, "ANSWER_CACHE_FILE", tmp_path / "c.json")
    a = Assistant(index=index)
    hits = index.search_hybrid("graduate visa", k=3)
    out = a._finalize("q", "The visa lasts forever with no conditions.", hits)
    assert out.abstained
    out2 = a._finalize("q", "ABSTAIN", hits)
    assert out2.abstained
    out3 = a._finalize("q", "You must be in the UK when you apply [1].", hits)
    assert not out3.abstained and out3.citations[0].n == 1


def test_answer_roundtrip():
    a = Answer("q", "x [1]", False)
    assert Answer.from_dict(a.to_dict()).answer == "x [1]"


def test_gold_matching_and_metrics():
    q = [{"gold_urls": ["gov.uk/graduate-visa"]}]
    assert is_gold({"url": "https://www.gov.uk/graduate-visa/eligibility"}, q[0]["gold_urls"])
    m = retrieval_metrics({"x": [[{"url": "https://other"}, {"url": "https://www.gov.uk/graduate-visa"}]]}, q, k=5)
    assert m["x"]["hit@k"] == 1.0 and m["x"]["mrr@k"] == 0.5


def test_extract_text_from_html():
    from rag.ingest import extract_text

    html = ("<html><head><title>Graduate visa - GOV.UK</title></head><body><nav>menu</nav><main>"
            "<h1>Graduate visa</h1>" + "<p>A Graduate visa gives you permission to stay in the UK after your course.</p>" * 8
            + "<h2>Eligibility</h2><ul><li>You must be in the UK</li></ul></main></body></html>")
    title, text = extract_text(html, "https://www.gov.uk/graduate-visa")
    assert "Graduate visa" in title
    assert "permission to stay" in text and "menu" not in text


def test_eval_end_to_end(tmp_path, monkeypatch, index):
    """Run the whole evaluation offline with stand-ins for Gemini."""
    from rag import config, embeddings, llm
    from rag.eval import run_eval

    index.save(tmp_path / "index")
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(config, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(config, "ANSWER_CACHE_FILE", tmp_path / "cache.json")
    monkeypatch.setattr(embeddings, "GeminiEmbedder", BowEmbedder)
    monkeypatch.setattr(llm, "generate", lambda p, **k: "ABSTAIN" if "Munich" in p else "You must be in the UK [1].")
    monkeypatch.setattr(llm, "generate_json", lambda p, **k: (
        {"scores": [{"id": i, "score": 3 - min(i, 3)} for i in range(20)]} if "Passages" in p
        else {"claims": [{"claim": "x", "supported": True}]}))
    assert run_eval.main([]) == 0
    r = json.loads((tmp_path / "results.json").read_text())
    assert set(r["retrieval"]) == {"bm25", "dense", "hybrid", "hybrid+rerank"}
    assert r["generation"]["faithfulness"] == 1.0
    assert (tmp_path / "results.md").exists()


def test_saved_page_is_used_instead_of_download(tmp_path, monkeypatch):
    from rag import ingest

    page = tmp_path / "About the PGWP - Canada.ca.html"
    page.write_text(
        '<html><head><link rel="canonical" href="https://www.canada.ca/en/immigration-refugees-citizenship/'
        'services/study-canada/work/after-graduation/about.html"><title>PGWP</title></head><body><main>'
        + "<p>The post-graduation work permit lets eligible graduates work in Canada.</p>" * 20
        + "</main></body></html>", encoding="utf-8")
    monkeypatch.setattr(ingest, "SAVED_PAGES_DIR", tmp_path)
    monkeypatch.setattr(ingest, "fetch", lambda url: (_ for _ in ()).throw(AssertionError("should not download")))
    src = [{"url": "https://www.canada.ca/en/immigration-refugees-citizenship/services/study-canada/work/after-graduation/about.html",
            "country": "Canada", "topic": "post_study_work", "title": "About the PGWP"}]
    docs, failures = ingest.ingest(src)
    assert len(docs) == 1 and not failures
    assert "post-graduation work permit" in docs[0]["text"]


def test_unresponsive_host_is_skipped_quickly(monkeypatch, tmp_path):
    from rag import ingest

    calls = []

    def slow(url):
        calls.append(url)
        raise RuntimeError("fetch failed: Read timed out.")

    monkeypatch.setattr(ingest, "SAVED_PAGES_DIR", tmp_path)
    monkeypatch.setattr(ingest, "fetch", slow)
    monkeypatch.setattr(ingest.time, "sleep", lambda s: None)
    src = [{"url": f"https://www.canada.ca/page{i}.html"} for i in range(4)]
    docs, failures = ingest.ingest(src)
    assert len(calls) == 1 and len(failures) == 4


def test_cache_path_follows_config(tmp_path, monkeypatch):
    from rag import cache, config

    monkeypatch.setattr(config, "ANSWER_CACHE_FILE", tmp_path / "c.json")
    assert cache.AnswerCache().path == tmp_path / "c.json"
