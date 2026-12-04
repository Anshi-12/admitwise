"""Forecast inflation and exchange rates on real World Bank data, then project each program's cost.

    python -m forecasting.run              # downloads World Bank data the first time
    python -m forecasting.run --refresh    # re-download
    python -m forecasting.run --offline    # use forecasting/data/worldbank.csv only

Outputs (forecasting/output/)
    forecasts.csv        program cost projections (USD and INR) + country series (history and forecast)
    forecast_costs.json  {program_id: projected yearly cost in USD for the enrollment year}
                         -> passed to the knowledge-based filter and HybridRecommender.rank()
    backtest.json        chosen model and backtest error per series, vs. the naive baseline
    summary.md           the same, as a table for the report

Cost projection (per program, country c, year t > BASE_YEAR):
    local_cost(t) = base_usd * fx_c(BASE) * prod_{s=BASE+1..t} (1 + inflation_c(s) / 100)
    usd_cost(t)   = local_cost(t) / fx_c(t)            fx_c = local currency per USD
    inr_cost(t)   = usd_cost(t) * fx_India(t)
Assumption: tuition and living costs grow with each country's consumer price inflation.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from . import config
from .models import select_and_forecast


def _series(raw: pd.DataFrame, series: str, country: str) -> pd.Series:
    d = raw[(raw["series"] == series) & (raw["country"] == country)]
    return d.set_index("year")["value"].astype(float).sort_index()


def forecast_series(raw: pd.DataFrame) -> tuple[dict, dict]:
    """Return {(series, country): DataFrame[year, value, low, high, kind]} and the backtest report."""
    paths, report = {}, {}
    last_target = max(config.TARGET_YEARS)
    for series in config.INDICATORS:
        metric = "mae" if series == "inflation_pct" else "mape"
        for country in config.COUNTRIES:
            y = _series(raw, series, country)
            if country == "US" and series == "lcu_per_usd":
                years = range(int(y.index.min()) if len(y) else config.START_YEAR, last_target + 1)
                paths[(series, country)] = pd.DataFrame(
                    {"year": list(years), "value": 1.0, "low": 1.0, "high": 1.0, "kind": "history"})
                continue
            if y.notna().sum() < 8:
                print(f"  ! not enough data for {series} / {country}; skipped")
                continue
            h = last_target - int(y.index.max())
            hist = pd.DataFrame({"year": y.index.astype(int), "value": y.values, "low": np.nan, "high": np.nan,
                                 "kind": "history"})
            if h <= 0:
                paths[(series, country)] = hist
                continue
            fc, rep = select_and_forecast(y, h, metric, config.BACKTEST_ORIGINS, config.INTERVAL)
            report[f"{series}:{country}"] = rep
            fut = pd.DataFrame({"year": fc.years, "value": fc.mean, "low": fc.low, "high": fc.high, "kind": "forecast"})
            if series == "lcu_per_usd":  # exchange rates can't go below zero
                fut[["value", "low", "high"]] = fut[["value", "low", "high"]].clip(lower=1e-6)
            paths[(series, country)] = pd.concat([hist, fut], ignore_index=True)
            print(f"  {series:<14} {country:<10} {rep['chosen']:<14} {rep['metric']} {rep['error']:.3f}"
                  f" (naive {rep['naive_error']:.3f})")
    return paths, report


def _at(path: pd.DataFrame, year: int, col: str = "value") -> float:
    row = path[path["year"] == year]
    if row.empty:
        raise KeyError(year)
    v = row.iloc[0][col]
    return float(row.iloc[0]["value"] if pd.isna(v) else v)


def project_costs(programs: pd.DataFrame, paths: dict) -> pd.DataFrame:
    years = [config.BASE_YEAR] + config.TARGET_YEARS
    inr = paths.get(("lcu_per_usd", "India"))
    rows = []
    for p in programs.to_dict(orient="records"):
        c = p["country"]
        infl, fx = paths.get(("inflation_pct", c)), paths.get(("lcu_per_usd", c))
        if infl is None or fx is None:
            continue
        base_usd = float(p["tuition_usd"]) + float(p["living_cost_usd"])
        base_local = base_usd * _at(fx, config.BASE_YEAR)
        growth = {"value": 1.0, "low": 1.0, "high": 1.0}
        for t in years:
            if t > config.BASE_YEAR:
                for k in growth:
                    growth[k] *= 1 + _at(infl, t, k) / 100
            # Low cost = low inflation and a strong USD (high local-per-USD); high cost = the opposite.
            usd = base_local * growth["value"] / _at(fx, t)
            usd_low = base_local * growth["low"] / _at(fx, t, "high")
            usd_high = base_local * growth["high"] / _at(fx, t, "low")
            kind = "history" if t == config.BASE_YEAR else "forecast"
            rows.append({"program_id": p["program_id"], "country": c, "metric": "total_cost_usd", "year": t,
                         "value": usd, "low": usd_low, "high": usd_high, "kind": kind})
            if inr is not None:
                rows.append({"program_id": p["program_id"], "country": c, "metric": "total_cost_inr", "year": t,
                             "value": usd * _at(inr, t), "low": usd_low * _at(inr, t, "low"),
                             "high": usd_high * _at(inr, t, "high"), "kind": kind})
    return pd.DataFrame(rows)


def country_rows(paths: dict) -> pd.DataFrame:
    rows = []
    inr = paths.get(("lcu_per_usd", "India"))
    for country in [c for c in config.COUNTRIES if c != "India"]:
        if (p := paths.get(("inflation_pct", country))) is not None:
            d = p[p["year"] >= config.HISTORY_FROM].assign(metric="inflation_pct")
            rows.append(d.assign(country=country))
        fx = paths.get(("lcu_per_usd", country))
        if fx is not None and inr is not None:  # rupees per unit of local currency
            m = fx.merge(inr, on="year", suffixes=("_l", "_i"))
            m = m[m["year"] >= config.HISTORY_FROM]
            d = pd.DataFrame({
                "year": m["year"], "value": m["value_i"] / m["value_l"],
                "low": m["low_i"].fillna(m["value_i"]) / m["high_l"].fillna(m["value_l"]),
                "high": m["high_i"].fillna(m["value_i"]) / m["low_l"].fillna(m["value_l"]),
                "kind": np.where((m["kind_l"] == "forecast") | (m["kind_i"] == "forecast"), "forecast", "history"),
            })
            d.loc[d["kind"] == "history", ["low", "high"]] = np.nan
            rows.append(d.assign(metric="fx_inr_per_local", country=country))
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    out["program_id"] = ""
    return out


def load_programs() -> pd.DataFrame:
    for path in (config.REPO_ROOT / "data" / "programs.csv", config.REPO_ROOT / "recommender" / "data" / "programs.csv"):
        if path.exists():
            df = pd.read_csv(path, dtype={"program_id": str})
            df["country"] = df["country"].replace({"USA": "US"})
            print(f"Programs: {len(df)} from {path.relative_to(config.REPO_ROOT)}")
            return df
    raise FileNotFoundError("No programs table found (data/programs.csv or recommender/data/programs.csv)")


def write_summary(report: dict) -> str:
    lines = ["| Series | Country | Model | Error | Naive | Better than naive |", "| --- | --- | --- | --- | --- | --- |"]
    for key, r in report.items():
        series, country = key.split(":")
        imp = f"{r['improvement_vs_naive_pct']:+.0f}%" if r["improvement_vs_naive_pct"] is not None else "n/a"
        lines.append(f"| {series} | {country} | {r['chosen']} | {r['metric']} {r['error']:.3f} | {r['naive_error']:.3f} | {imp} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    from .worldbank import load

    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args(argv)
    if args.offline and not config.RAW_FILE.exists():
        print(f"--offline needs {config.RAW_FILE}")
        return 1
    raw = load(refresh=args.refresh and not args.offline)
    print(f"World Bank data: {len(raw)} observations, {raw['year'].min()}-{raw['year'].max()}")

    paths, report = forecast_series(raw)
    programs = load_programs()
    prog = project_costs(programs, paths)
    ctry = country_rows(paths)
    cols = ["program_id", "country", "metric", "year", "value", "low", "high", "kind"]
    out = pd.concat([prog, ctry], ignore_index=True)[cols]

    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(config.FORECASTS_CSV, index=False)
    enroll = prog[(prog["metric"] == "total_cost_usd") & (prog["year"] == config.ENROLL_YEAR)]
    costs = {r.program_id: round(float(r.value), 2) for r in enroll.itertuples()}
    config.FORECAST_COSTS_JSON.write_text(json.dumps(costs, indent=1))
    config.BACKTEST_JSON.write_text(json.dumps(
        {"base_year": config.BASE_YEAR, "enroll_year": config.ENROLL_YEAR, "interval": config.INTERVAL,
         "series": report}, indent=2))
    config.SUMMARY_MD.write_text(write_summary(report))

    print(f"\nProjected {len(costs)} program costs for {config.ENROLL_YEAR}.")
    print(f"Wrote {config.FORECASTS_CSV}, forecast_costs.json, backtest.json, summary.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
