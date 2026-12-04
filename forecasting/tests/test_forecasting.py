"""Offline tests on a synthetic World Bank-shaped dataset."""
import json

import numpy as np
import pandas as pd
import pytest

from forecasting import config, run
from forecasting.models import backtest, fit_predict, select_and_forecast


def fake_raw():
    rng = np.random.default_rng(0)
    years = list(range(2000, 2025))
    fx_base = {"US": 1, "Canada": 1.3, "UK": 0.75, "Germany": 0.9, "Australia": 1.4, "India": 50}
    rows = []
    for c, (iso, _) in config.COUNTRIES.items():
        for i, y in enumerate(years):
            rows.append({"series": "inflation_pct", "country": c, "iso3": iso, "year": y,
                         "value": 2.5 + rng.normal(0, 0.8) + (3 if c == "India" else 0)})
            if c != "US":
                rows.append({"series": "lcu_per_usd", "country": c, "iso3": iso, "year": y,
                             "value": fx_base[c] * (1 + 0.03 * i if c == "India" else 1 + 0.002 * i) + rng.normal(0, 0.01)})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("model", ["naive", "drift", "mean", "holt", "arima"])
def test_every_model_forecasts_with_ordered_interval(model):
    y = pd.Series(np.linspace(10, 20, 20) + np.sin(np.arange(20)), index=range(2005, 2025))
    fc = fit_predict(y, 3, model)
    assert fc.years == [2025, 2026, 2027]
    assert np.all(fc.low <= fc.mean + 1e-9) and np.all(fc.mean <= fc.high + 1e-9)


def test_backtest_prefers_drift_on_a_trend():
    y = pd.Series(np.arange(20, dtype=float) * 2 + 5, index=range(2005, 2025))
    assert backtest(y, "drift", 5, "mae") < backtest(y, "naive", 5, "mae")
    fc, rep = select_and_forecast(y, 2, "mae", 5)
    assert rep["improvement_vs_naive_pct"] > 0


def test_pipeline_end_to_end(tmp_path, monkeypatch):
    raw = fake_raw()
    raw_file = tmp_path / "worldbank.csv"
    raw.to_csv(raw_file, index=False)
    for name, val in {"RAW_FILE": raw_file, "OUT_DIR": tmp_path / "out",
                      "FORECASTS_CSV": tmp_path / "out" / "forecasts.csv",
                      "FORECAST_COSTS_JSON": tmp_path / "out" / "forecast_costs.json",
                      "BACKTEST_JSON": tmp_path / "out" / "backtest.json",
                      "SUMMARY_MD": tmp_path / "out" / "summary.md"}.items():
        monkeypatch.setattr(config, name, val)
    programs = pd.DataFrame([
        {"program_id": "P1", "country": "Canada", "tuition_usd": 30000, "living_cost_usd": 15000},
        {"program_id": "P2", "country": "US", "tuition_usd": 40000, "living_cost_usd": 20000},
    ])
    monkeypatch.setattr(run, "load_programs", lambda: programs)
    assert run.main(["--offline"]) == 0

    out = pd.read_csv(tmp_path / "out" / "forecasts.csv", dtype={"program_id": str})
    p2 = out[(out["program_id"] == "P2") & (out["metric"] == "total_cost_usd")].set_index("year")
    assert p2.loc[config.BASE_YEAR, "value"] == pytest.approx(60000)
    assert p2.loc[2028, "value"] > p2.loc[config.BASE_YEAR, "value"]          # US costs grow with inflation
    assert (p2["low"] <= p2["value"] + 1e-6).all() and (p2["value"] <= p2["high"] + 1e-6).all()
    inr = out[(out["program_id"] == "P1") & (out["metric"] == "total_cost_inr")]
    assert not inr.empty and (inr["value"] > 0).all()
    assert {"inflation_pct", "fx_inr_per_local"} <= set(out["metric"])
    costs = json.loads((tmp_path / "out" / "forecast_costs.json").read_text())
    assert set(costs) == {"P1", "P2"}
    bt = json.loads((tmp_path / "out" / "backtest.json").read_text())
    assert "inflation_pct:Canada" in bt["series"]
