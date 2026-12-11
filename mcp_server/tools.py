"""Plain-Python implementations of the AdmitWise MCP tools.

Kept separate from server.py so they can be tested without an MCP client. Every tool
reuses the same code path as the Streamlit app (app/lib/integrations.py), so the answers
an agent gets over MCP match what a student sees in the UI.
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

import app.lib  # noqa: E402,F401  (puts the repo root on sys.path)
from app.lib import integrations as ig  # noqa: E402
from app.lib.profile import COUNTRIES, Profile  # noqa: E402

TIER_ORDER = {"reach": 0, "match": 1, "safety": 2}


def _clean(v):
    """Make values JSON-safe (NaN -> None, numpy -> python)."""
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    if hasattr(v, "item"):
        v = v.item()
        if isinstance(v, float) and math.isnan(v):
            return None
    return v


def _programs() -> pd.DataFrame:
    df = ig.load_programs().data
    if df is None:
        raise RuntimeError("Program data not found (data/programs.csv or recommender/data/programs.csv).")
    return df


def _norm_countries(countries: list[str] | None) -> list[str]:
    if not countries:
        return list(COUNTRIES)
    aliases = {"usa": "US", "united states": "US", "us": "US", "united kingdom": "UK", "uk": "UK",
               "britain": "UK", "canada": "Canada", "germany": "Germany", "australia": "Australia"}
    out = []
    for c in countries:
        k = aliases.get(str(c).strip().lower())
        if k and k not in out:
            out.append(k)
    return out or list(COUNTRIES)


# ---- tools --------------------------------------------------------------------
def list_programs(country: str | None = None, field: str | None = None) -> dict:
    """The program catalogue, optionally narrowed by country and field."""
    df = _programs()
    costs = ig.load_forecast_costs()
    if country:
        df = df[df["country"].isin(_norm_countries([country]))]
    if field:
        df = df[df["field"].str.lower().str.contains(field.strip().lower(), na=False)]
    rows = []
    for _, r in df.iterrows():
        pid = str(r["program_id"])
        current = _clean(r.get("tuition_usd", 0)) or 0
        living = _clean(r.get("living_cost_usd", 0)) or 0
        rows.append({
            "program_id": pid,
            "university": r.get("university", ""),
            "program": r.get("program_name", r.get("program", "")),
            "country": r.get("country", ""),
            "field": r.get("field", ""),
            "cost_per_year_usd_now": round(float(current) + float(living)),
            "cost_per_year_usd_forecast": round(costs[pid]) if pid in costs else None,
            "url": _clean(r.get("url")),
        })
    return {"count": len(rows), "programs": rows}


def recommend_programs(field: str, gpa: float, budget_usd: float, interests: str,
                       countries: list[str] | None = None, gpa_scale: float = 4.0,
                       english_test: str | None = None, english_score: float | None = None,
                       gre: int | None = None, degree: str = "Masters", top_k: int = 10) -> dict:
    """Knowledge-based filter -> hybrid recommender (CF + content + affordability) -> reach/match/safety."""
    p = Profile(field=field, degree=degree, gpa=float(gpa), gpa_scale=float(gpa_scale),
                english_test={"type": english_test or "None yet", "score": english_score},
                gre=gre, budget_usd=int(budget_usd), countries=_norm_countries(countries),
                interests=interests).normalise()
    errs = p.validate()
    if errs:
        return {"error": " ".join(errs)}
    res = ig.get_shortlist(p.to_dict(), top_k=top_k)
    kf = (res.meta or {}).get("filter")
    constraints = None
    if kf is not None:
        constraints = {"summary": kf.summary(), "passed": len(kf.candidate_ids), "total": kf.total,
                       "excluded_by": dict(kf.exclusion_counts), "suggestions": list(kf.relaxations)}
    items = sorted(res.data or [], key=lambda it: (TIER_ORDER.get(it.get("tier"), 9), -it.get("score", 0)))
    programs = [{
        "program_id": it["program_id"],
        "university": it.get("university"),
        "program": it.get("program_name"),
        "country": it.get("country"),
        "tier": it.get("tier"),
        "score": round(float(it.get("score", 0)), 3),
        "score_breakdown": it.get("breakdown"),
        "cost_per_year_usd": _clean(it.get("estimated_cost_usd")),
        "reasons": it.get("reasons", []),
        "notes": it.get("notes", []),
    } for it in items]
    return {
        "profile_used": {"field": p.field, "gpa_on_4": p.gpa_4, "budget_usd": p.budget_usd,
                         "countries": p.countries, "interests": p.interests},
        "constraints": constraints,
        "programs": programs,
        "source": res.source,
        "problems": res.problems,
        "tiers": "reach < 50% estimated admission, match 50-75%, safety >= 75%",
    }


def forecast_cost(program_id: str) -> dict:
    """Projected yearly cost of a program (USD and INR, 80% intervals) from the World Bank forecasts."""
    df = ig.load_forecasts().data
    if df is None:
        return {"error": "Forecasts not built yet: run `python -m forecasting.run`."}
    pid = program_id.strip()
    rows = df[df["program_id"].str.upper() == pid.upper()]
    if rows.empty:
        progs = _programs()
        hit = progs[progs["university"].str.lower().str.contains(pid.lower(), na=False)
                    | progs["program_name"].str.lower().str.contains(pid.lower(), na=False)]
        if hit.empty:
            return {"error": f"Unknown program '{program_id}'. Call list_programs to see valid ids."}
        pid = str(hit.iloc[0]["program_id"])
        rows = df[df["program_id"] == pid]
    info = _programs().set_index("program_id").loc[pid]
    series = []
    for _, r in rows.sort_values(["metric", "year"]).iterrows():
        series.append({"metric": r["metric"], "year": int(r["year"]), "kind": r.get("kind", ""),
                       "value": round(float(r["value"]), 2), "low_80": _clean(round(float(r["low"]), 2)),
                       "high_80": _clean(round(float(r["high"]), 2))})
    return {
        "program_id": pid,
        "university": info.get("university"),
        "program": info.get("program_name", info.get("program")),
        "country": info.get("country"),
        "method": ("Tuition and living costs grown by forecast inflation (best of naive / drift / mean / "
                   "damped Holt / ARIMA by rolling-origin backtest), converted with forecast exchange rates; "
                   "World Bank data, 80% prediction intervals."),
        "series": series,
    }


def ask_visa_question(question: str, country: str | None = None) -> dict:
    """Grounded answer from official government visa pages, with citations; abstains when unsupported."""
    from rag import get_assistant

    c = _norm_countries([country])[0] if country else None
    try:
        a = get_assistant(use_cache=True)
        ans = a.ask(question, country=c)
    except Exception as e:  # noqa: BLE001 - e.g. missing GEMINI_API_KEY or quota
        return {"error": f"Visa assistant unavailable: {e}"}
    return {
        "question": question,
        "country": c,
        "abstained": ans.abstained,
        "answer": ans.answer,
        "citations": [{"n": ci.n, "title": ci.title, "url": ci.url} for ci in ans.citations],
        "from_cache": getattr(ans, "from_cache", False),
    }
