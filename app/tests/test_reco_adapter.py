"""The app <-> Shanila's recommender adapter. Skipped until recommender/ is in the repo.

sentence-transformers is replaced by a tiny stand-in so this runs offline and fast.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

APP = Path(__file__).resolve().parents[1]
REPO = APP.parent
sys.path.insert(0, str(APP))
sys.path.insert(0, str(REPO))

pytestmark = pytest.mark.skipif(not (REPO / "recommender" / "models" / "hybrid.py").exists(),
                                reason="Shanila's recommender is not in this checkout")

import lib.integrations as integ  # noqa: E402
import lib.profile as prof  # noqa: E402


class _FakeST:
    def __init__(self, *a, **k):
        pass

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        single = isinstance(texts, str)
        texts = [texts] if single else texts
        out = []
        for t in texts:
            v = np.zeros(64, np.float32)
            for w in t.lower().split():
                v[hash(w) % 64] += 1
            out.append(v / (np.linalg.norm(v) or 1))
        arr = np.vstack(out)
        return arr[0] if single else arr


@pytest.fixture()
def fake_st(monkeypatch):
    mod = types.ModuleType("sentence_transformers")
    mod.SentenceTransformer = _FakeST
    monkeypatch.setitem(sys.modules, "sentence_transformers", mod)
    for name in [m for m in sys.modules if m.startswith("recommender")]:
        monkeypatch.delitem(sys.modules, name)
    integ._fitted_hybrid.cache_clear()
    yield
    integ._fitted_hybrid.cache_clear()


def test_profile_mapping():
    p = prof.load_demo_profile().to_dict()
    out = integ.to_reco_profile(p, ["Computer Science", "Data Science"])
    assert out["field"] == "Data Science"
    assert "USA" in out["countries"] and "US" not in out["countries"]
    assert 0 < out["gpa"] <= 4.0
    out2 = integ.to_reco_profile({**p, "field": "Public Health"}, ["Data Science"])
    assert "field" not in out2 and out2["interests"].startswith("Public Health")


def test_live_shortlist_from_hybrid(fake_st):
    p = prof.load_demo_profile().to_dict()
    p["budget_usd"] = 200000
    res = integ.get_shortlist(p)
    assert res.data, res.problems
    for item in res.data:
        assert item["tier"] in integ.TIERS
        assert set(item["breakdown"]) == set(integ.BREAKDOWN_LABELS.values())
        assert abs(sum(item["breakdown"].values()) - item["score"]) < 0.02 or item["score"] == 0


def test_programs_fallback_normalises_country():
    res = integ.load_programs()
    assert res.data is not None and "program_name" in res.data.columns
    assert "USA" not in set(res.data["country"])


def test_eval_metrics_loaded():
    res = integ.load_reco_eval()
    assert res.data is not None


def test_real_table_waits_for_retrained_recommender(tmp_path, monkeypatch):
    import pandas as pd

    real = tmp_path / "programs.csv"
    pd.DataFrame([{"program_id": "US-X", "university": "Real U", "program": "MS CS", "country": "USA",
                   "field": "Computer Science", "tuition_usd": 1, "living_cost_usd": 1}]).to_csv(real, index=False)
    monkeypatch.setattr(integ, "PROGRAMS_CSV", real)
    res = integ.load_programs()                       # recommender still on MOCK ids -> its programs
    assert "US-X" not in set(res.data["program_id"]) and res.problems
    reco = tmp_path / "reco.csv"
    pd.read_csv(real).to_csv(reco, index=False)       # recommender rebuilt on the real table
    monkeypatch.setattr(integ, "RECO_PROGRAMS_CSV", reco)
    res = integ.load_programs()
    assert set(res.data["program_id"]) == {"US-X"} and not res.problems
    assert res.data["country"].iloc[0] == "US"
