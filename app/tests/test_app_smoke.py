"""Smoke-test every page offline (no API key, no network).

Teammates' files are written to a temp folder and the app's paths are pointed at it.
The LLM and embedder are replaced with small deterministic stand-ins.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP.parent))

from streamlit.testing.v1 import AppTest  # noqa: E402

import lib.integrations as integ  # noqa: E402
import lib.profile as prof  # noqa: E402
import lib.ui as ui  # noqa: E402
from rag import config as rag_config  # noqa: E402
from rag import llm as rag_llm  # noqa: E402
from rag.answer import Assistant  # noqa: E402
from rag.chunking import chunk_document  # noqa: E402
from rag.index import HybridIndex  # noqa: E402
from rag.tests.test_rag import DOCS, BowEmbedder  # noqa: E402


@pytest.fixture()
def env(tmp_path, monkeypatch):
    progs = tmp_path / "programs.csv"
    progs.write_text(
        "program_id,university,program_name,country,field,url,tuition_usd,living_cost_usd\n"
        "P001,University of Toronto,MSc Applied Computing,Canada,Computer Science,https://example.edu/p1,42000,18000\n"
        "P002,TU Munich,MSc Data Engineering,Germany,Data Science,https://example.edu/p2,0,14000\n"
    )
    sl = tmp_path / "shortlist.json"
    sl.write_text(json.dumps([
        {"program_id": "P001", "tier": "match", "score": 0.81, "breakdown": {"cf": 0.4, "content": 0.3, "cost": 0.11}},
        {"program_id": "P002", "tier": "safety", "score": 0.77, "breakdown": {"cf": 0.3, "content": 0.3, "cost": 0.17}},
    ]))
    fc = tmp_path / "forecasts.csv"
    fc.write_text("program_id,metric,year,value,low,high,kind\n"
                  "P001,tuition_usd,2024,39000,,,history\nP001,tuition_usd,2025,40500,,,history\n"
                  "P001,tuition_usd,2026,42000,41000,43500,forecast\nP001,tuition_usd,2027,43400,41800,45200,forecast\n")
    monkeypatch.setattr(integ, "PROGRAMS_CSV", progs)
    monkeypatch.setattr(integ, "SHORTLIST_JSON", sl)
    monkeypatch.setattr(integ, "FORECASTS_CSV", fc)
    monkeypatch.setattr(integ, "RECO_EVAL_JSON", tmp_path / "missing.json")
    # isolate from Shanila's real recommender data, if it is in the checkout
    monkeypatch.setattr(integ, "RECO_DATA_DIR", tmp_path / "no_reco")
    monkeypatch.setattr(integ, "RECO_PROGRAMS_CSV", tmp_path / "no_reco" / "programs.csv")
    monkeypatch.setattr(integ, "RECO_EVAL_DATA_JSON", tmp_path / "no_reco" / "eval.json")
    monkeypatch.setattr(integ, "FORECAST_COSTS_JSON", tmp_path / "no_fc" / "costs.json")
    monkeypatch.setattr(integ, "FORECAST_BACKTEST_JSON", tmp_path / "no_fc" / "backtest.json")
    monkeypatch.setattr(prof, "PROFILE_FILE", tmp_path / "profile.json")
    monkeypatch.setattr(rag_config, "ANSWER_CACHE_FILE", tmp_path / "cache.json")
    monkeypatch.setattr(rag_config, "RERANKER", "none")

    chunks = [c.to_dict() for d in DOCS for c in chunk_document(d, max_chars=300, min_chars=10)]
    a = Assistant(index=HybridIndex.build(chunks, BowEmbedder()))
    monkeypatch.setattr(ui, "_assistant", lambda: a)
    monkeypatch.setattr(rag_llm, "generate", lambda prompt, **k: "You can work after graduating [1].")
    prof.save_profile(prof.load_demo_profile())
    return tmp_path


@pytest.mark.parametrize("page", ["0_overview", "1_profile", "2_shortlist", "3_program", "4_assistant", "5_evaluation"])
def test_page_renders(env, page):
    at = AppTest.from_file(str(APP / "pages" / f"{page}.py"), default_timeout=30).run()
    assert not at.exception, at.exception


def test_assistant_answers_with_citation(env):
    at = AppTest.from_file(str(APP / "pages" / "4_assistant.py"), default_timeout=30).run()
    at.chat_input[0].set_value("Can I work after graduation in Canada?").run()
    assert not at.exception
    reply = at.chat_message[-1]
    assert reply.name == "assistant"
    assert "work after graduating [1]" in " ".join(m.value for m in reply.markdown)
    assert any("Sources (1)" in e.label for e in reply.expander)


def test_shortlist_shows_tiers(env):
    at = AppTest.from_file(str(APP / "pages" / "2_shortlist.py"), default_timeout=30).run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Match · 1" in text and "Safety · 1" in text


def test_explain_runs(env):
    at = AppTest.from_file(str(APP / "pages" / "3_program.py"), default_timeout=30).run()
    btn = next(b for b in at.button if b.label == "Explain this recommendation")
    btn.click().run()
    assert not at.exception
