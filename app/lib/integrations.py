"""Read teammates' outputs. Person 3 never writes these files.

Sources, in order of preference:
  Programs   data/programs.csv (Person 1)  ->  recommender/data/programs.csv (Shanila's dataset)
  Forecasts  forecasting/output/forecasts.csv (Person 1)
  Shortlist  Shanila's HybridRecommender (live)  ->  recommender.rank()  ->  recommender/output/shortlist.json
             ->  recommender/data/recommendations.json (her saved example run)
  Metrics    recommender/output/eval.json  ->  recommender/data/evaluation_results.json

The adapter below maps the app's profile to the format Shanila's model expects and maps her
output back to the app's shortlist format, so neither side has to change its code.
"""
from __future__ import annotations

import functools
import importlib
import json
from dataclasses import dataclass

import pandas as pd

from . import REPO_ROOT

PROGRAMS_CSV = REPO_ROOT / "data" / "programs.csv"
RECO_DATA_DIR = REPO_ROOT / "recommender" / "data"
RECO_PROGRAMS_CSV = RECO_DATA_DIR / "programs.csv"
RECO_EXAMPLE_JSON = RECO_DATA_DIR / "recommendations.json"
FORECASTS_CSV = REPO_ROOT / "forecasting" / "output" / "forecasts.csv"
FORECAST_COSTS_JSON = REPO_ROOT / "forecasting" / "output" / "forecast_costs.json"
FORECAST_BACKTEST_JSON = REPO_ROOT / "forecasting" / "output" / "backtest.json"
SHORTLIST_JSON = REPO_ROOT / "recommender" / "output" / "shortlist.json"
RECO_EVAL_JSON = REPO_ROOT / "recommender" / "output" / "eval.json"
RECO_EVAL_DATA_JSON = RECO_DATA_DIR / "evaluation_results.json"

PROGRAM_COLS = ["program_id", "university", "program_name", "country", "field"]
FORECAST_COLS = ["program_id", "metric", "year", "value"]
TIERS = ["reach", "match", "safety"]

# The app uses "US"; Shanila's dataset uses "USA".
APP_TO_RECO_COUNTRY = {"US": "USA"}
RECO_TO_APP_COUNTRY = {v: k for k, v in APP_TO_RECO_COUNTRY.items()}
# Weights inside Shanila's hybrid score (recommender/models/hybrid.py)
HYBRID_WEIGHTS = {"cf_score": 0.55, "content_score": 0.35, "affordability_score": 0.10}
BREAKDOWN_LABELS = {"cf_score": "admission chance (CF)", "content_score": "interest match (content)",
                    "affordability_score": "affordability"}


@dataclass
class Loaded:
    data: object | None
    source: str
    problems: list[str]
    meta: dict | None = None


def _normalise_programs(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "program_name" not in df.columns and "program" in df.columns:
        df["program_name"] = df["program"]
    if "country" in df.columns:
        df["country"] = df["country"].replace(RECO_TO_APP_COUNTRY)
    df["program_id"] = df["program_id"].astype(str)
    return df


def load_programs() -> Loaded:
    """Person 1's real table (data/programs.csv) once the recommender has been rebuilt on it;
    until then, the recommender's own sample programs, so the shortlist and lookups agree."""
    real = PROGRAMS_CSV.exists()
    reco = RECO_PROGRAMS_CSV.exists()
    if real and reco:
        real_ids = set(pd.read_csv(PROGRAMS_CSV, dtype={"program_id": str}, usecols=["program_id"])["program_id"])
        reco_ids = set(pd.read_csv(RECO_PROGRAMS_CSV, dtype={"program_id": str}, usecols=["program_id"])["program_id"])
        if not real_ids & reco_ids:
            df = _normalise_programs(pd.read_csv(RECO_PROGRAMS_CSV, dtype={"program_id": str}))
            note = ("The real program table (data/programs.csv) is ready, but the recommender hasn't been "
                    "retrained on it yet, so its sample programs are shown for now.")
            return Loaded(df, str(RECO_PROGRAMS_CSV), [note])
    for path in (PROGRAMS_CSV, RECO_PROGRAMS_CSV):
        if path.exists():
            df = _normalise_programs(pd.read_csv(path, dtype={"program_id": str}))
            missing = [c for c in PROGRAM_COLS if c not in df.columns]
            return Loaded(df, str(path), [f"{path.name} is missing columns: {missing}"] if missing else [])
    return Loaded(None, str(PROGRAMS_CSV), ["Waiting for program data (data/programs.csv or recommender/data/programs.csv)"])


def load_forecast_costs() -> dict[str, float]:
    """Projected yearly cost (USD) per program for the enrollment year, from Person 1's forecasts."""
    if FORECAST_COSTS_JSON.exists():
        return {str(k): float(v) for k, v in json.loads(FORECAST_COSTS_JSON.read_text(encoding="utf-8")).items()}
    return {}


def load_forecast_backtest() -> Loaded:
    if not FORECAST_BACKTEST_JSON.exists():
        return Loaded(None, str(FORECAST_BACKTEST_JSON), ["Run `python -m forecasting.run` to create the forecasts"])
    return Loaded(json.loads(FORECAST_BACKTEST_JSON.read_text(encoding="utf-8")), str(FORECAST_BACKTEST_JSON), [])


def apply_knowledge_filter(profile: dict, programs: pd.DataFrame | None, costs: dict[str, float]):
    """Person 1's knowledge-based filter; returns a FilterResult or None if unavailable."""
    if programs is None:
        return None
    try:
        from data.knowledge_filter import KnowledgeFilter
    except ModuleNotFoundError:
        return None
    return KnowledgeFilter(programs).apply(profile, costs)


def load_forecasts() -> Loaded:
    if not FORECASTS_CSV.exists():
        return Loaded(None, str(FORECASTS_CSV), ["Run `python -m forecasting.run` to create the cost forecasts"])
    df = pd.read_csv(FORECASTS_CSV, dtype={"program_id": str}, keep_default_na=False, na_values=[""])
    df["program_id"] = df["program_id"].fillna("").astype(str)
    if "country" not in df.columns:
        df["country"] = ""
    df["country"] = df["country"].fillna("").astype(str)
    missing = [c for c in FORECAST_COLS if c not in df.columns]
    if "kind" not in df.columns:
        df["kind"] = "forecast"
    return Loaded(df, str(FORECASTS_CSV), [f"forecasts.csv is missing columns: {missing}"] if missing else [])


# ---- Shanila's recommender ---------------------------------------------------
def to_reco_profile(profile: dict, known_fields: list[str] | None = None) -> dict:
    """App profile -> the dict HybridRecommender.rank() expects."""
    out: dict = {
        "gpa": profile.get("gpa_4") or profile.get("gpa"),
        "budget_usd": profile.get("budget_usd"),
        "interests": profile.get("interests", ""),
        "countries": [APP_TO_RECO_COUNTRY.get(c, c) for c in profile.get("countries", [])],
    }
    if profile.get("gre"):
        out["gre"] = profile["gre"]
    eng = profile.get("english_test") or {}
    if eng.get("type") == "TOEFL" and eng.get("score"):
        out["toefl"] = eng["score"]
    # Her model filters on an exact field name; only pass it when it matches one in her data,
    # otherwise the field still reaches the content model through the interests text.
    field = (profile.get("field") or "").strip()
    if field:
        match = next((f for f in (known_fields or []) if f.lower() == field.lower()), None)
        if match:
            out["field"] = match
        else:
            out["interests"] = f"{field} {out['interests']}".strip()
    return out


def from_reco_item(item: dict) -> dict:
    """One HybridRecommender result -> the app's shortlist item."""
    breakdown = {BREAKDOWN_LABELS[k]: round(w * float(item.get(k, 0.0)), 4) for k, w in HYBRID_WEIGHTS.items()}
    return {
        "program_id": str(item["program_id"]),
        "tier": str(item.get("tier", "")).lower(),
        "score": float(item.get("score", 0.0)),
        "breakdown": breakdown,
        "reasons": item.get("reasons", []),
        "university": item.get("university", ""),
        "program_name": item.get("program", item.get("program_name", "")),
        "country": RECO_TO_APP_COUNTRY.get(item.get("country", ""), item.get("country", "")),
        "estimated_cost_usd": item.get("estimated_cost_usd"),
    }


@functools.lru_cache(maxsize=1)
def _fitted_hybrid():
    """Fit Shanila's HybridRecommender once per app session."""
    from recommender.models.hybrid import HybridRecommender

    students = pd.read_csv(RECO_DATA_DIR / "students.csv")
    programs = pd.read_csv(RECO_PROGRAMS_CSV)
    admissions = pd.read_csv(RECO_DATA_DIR / "admissions.csv")
    return HybridRecommender().fit(students, programs, admissions), sorted(programs["field"].dropna().unique())


def _validate_shortlist(items) -> list[str]:
    if not isinstance(items, list):
        return ["shortlist must be a JSON list"]
    probs = []
    for i, it in enumerate(items[:50]):
        for k in ("program_id", "tier", "score"):
            if k not in it:
                probs.append(f"item {i} is missing '{k}'")
        if it.get("tier") not in TIERS:
            probs.append(f"item {i} has tier '{it.get('tier')}' (expected reach/match/safety)")
    return probs[:5]


def get_shortlist(profile: dict, top_k: int = 15) -> Loaded:
    costs = load_forecast_costs()
    progs = load_programs().data
    kf = apply_knowledge_filter(profile, progs, costs)
    meta = {"filter": kf, "forecast_costs": bool(costs)}
    # 1. Shanila's hybrid model, live, on the programs that pass Person 1's filter
    if (RECO_DATA_DIR / "students.csv").exists():
        try:
            model, fields = _fitted_hybrid()
            cand = kf.candidate_ids if kf is not None else None
            if cand is not None and not cand:
                return Loaded([], "Person 1's knowledge-based filter", [], meta)
            ranked = model.rank(to_reco_profile(profile, fields), candidate_ids=cand,
                                forecast_costs=costs or None, top_k=top_k)
            items = [from_reco_item(r) for r in ranked]
            if kf is not None:
                for it in items:
                    it["notes"] = kf.notes.get(it["program_id"], [])
            problems = [] if items else [
                "No programs passed the filters for this profile (field, countries, GPA, budget). "
                "Try more countries or a higher budget."]
            src = "Shanila's HybridRecommender (live)" + (" on Person 1's filtered candidates" if kf else "")
            return Loaded(items, src, problems, meta)
        except ModuleNotFoundError as e:
            missing = e.name or "a package"
            note = (f"Live ranking needs `{missing}`: run `pip install -r recommender/requirements.txt`. "
                    "Showing the recommender's saved example run instead.")
            if RECO_EXAMPLE_JSON.exists():
                items = [from_reco_item(r) for r in json.loads(RECO_EXAMPLE_JSON.read_text(encoding="utf-8"))]
                return Loaded(items, "recommender/data/recommendations.json (saved example)", [note], meta)
            return Loaded(None, "recommender", [note], meta)
        except Exception as e:  # noqa: BLE001 - show the error instead of crashing the page
            return Loaded(None, "recommender", [f"Shanila's recommender failed: {e}"], meta)
    # 2. A plain rank(profile) function, per the original contract
    try:
        mod = importlib.import_module("recommender")
        if hasattr(mod, "rank"):
            items = mod.rank(profile)
            return Loaded(items, "recommender.rank(profile)", _validate_shortlist(items))
    except ModuleNotFoundError:
        pass
    except Exception as e:  # noqa: BLE001
        return Loaded(None, "recommender.rank(profile)", [f"recommender.rank failed: {e}"])
    # 3. A precomputed file
    if SHORTLIST_JSON.exists():
        items = json.loads(SHORTLIST_JSON.read_text(encoding="utf-8"))
        return Loaded(items, str(SHORTLIST_JSON), _validate_shortlist(items))
    return Loaded(None, "recommender", ["Waiting for Shanila's recommender"])


def load_reco_eval() -> Loaded:
    for path in (RECO_EVAL_JSON, RECO_EVAL_DATA_JSON):
        if path.exists():
            return Loaded(json.loads(path.read_text(encoding="utf-8")), str(path), [])
    return Loaded(None, str(RECO_EVAL_JSON), ["Waiting for the recommender's evaluation results"])


def program_lookup(programs: pd.DataFrame | None) -> dict[str, dict]:
    if programs is None:
        return {}
    return {str(r["program_id"]): r for r in programs.to_dict(orient="records")}
