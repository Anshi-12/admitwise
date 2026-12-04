"""Forecasting models for short annual series, with rolling-origin backtesting.

Candidates
    naive   next year = this year                     (baseline every model must beat)
    drift   straight line through first and last value
    mean    long-run mean (a sensible baseline for inflation, which reverts)
    holt    exponential smoothing with a damped trend (statsmodels ETS)
    arima   small ARIMA grid, order picked by AIC

Selection: each candidate is backtested with one-step-ahead forecasts from the last
BACKTEST_ORIGINS years (expanding window). The lowest error wins: MAE for rates in % points
(inflation), MAPE for levels (exchange rates). The winner is refit on all data to forecast.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

Z = {0.80: 1.2816, 0.90: 1.6449, 0.95: 1.96}
MODELS = ["naive", "drift", "mean", "holt", "arima"]


@dataclass
class Forecast:
    years: list[int]
    mean: np.ndarray
    low: np.ndarray
    high: np.ndarray
    model: str


def _resid_sigma(y: np.ndarray, fitted: np.ndarray) -> float:
    r = (y - fitted)[~np.isnan(fitted)]
    return float(np.std(r, ddof=1)) if len(r) > 2 else float(np.std(y, ddof=1) or 1.0)


def fit_predict(y: pd.Series, h: int, model: str, interval: float = 0.80) -> Forecast:
    """y: values indexed by consecutive integer years. Returns h forecasts after the last year."""
    y = y.dropna().sort_index().astype(float)
    vals = y.to_numpy()
    last = int(y.index.max())
    years = list(range(last + 1, last + h + 1))
    z = Z.get(interval, 1.2816)
    steps = np.arange(1, h + 1)

    if model == "naive":
        sigma = float(np.std(np.diff(vals), ddof=1)) if len(vals) > 2 else 0.0
        mean = np.repeat(vals[-1], h)
        half = z * sigma * np.sqrt(steps)
    elif model == "drift":
        slope = (vals[-1] - vals[0]) / max(len(vals) - 1, 1)
        mean = vals[-1] + slope * steps
        fitted = np.concatenate([[np.nan], vals[:-1] + slope])
        sigma = _resid_sigma(vals, fitted)
        half = z * sigma * np.sqrt(steps * (1 + steps / max(len(vals), 1)))
    elif model == "mean":
        mu = float(vals.mean())
        sigma = float(np.std(vals, ddof=1)) if len(vals) > 2 else 0.0
        mean = np.repeat(mu, h)
        half = np.repeat(z * sigma * math.sqrt(1 + 1 / len(vals)), h)
    elif model == "holt":
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ExponentialSmoothing(vals, trend="add", damped_trend=True, initialization_method="estimated").fit()
        mean = np.asarray(fit.forecast(h))
        sigma = _resid_sigma(vals, np.asarray(fit.fittedvalues))
        half = z * sigma * np.sqrt(steps)
    elif model == "arima":
        from statsmodels.tsa.arima.model import ARIMA

        best = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for order, trend in [((1, 0, 0), "c"), ((0, 1, 1), "n"), ((1, 1, 0), "n"), ((1, 1, 1), "n"), ((0, 1, 0), "t")]:
                try:
                    res = ARIMA(vals, order=order, trend=trend).fit()
                except Exception:  # noqa: BLE001 - some orders fail on short series
                    continue
                if best is None or res.aic < best.aic:
                    best = res
        if best is None:
            return fit_predict(y, h, "naive", interval)
        fc = best.get_forecast(h)
        mean = np.asarray(fc.predicted_mean)
        ci = np.asarray(fc.conf_int(alpha=1 - interval))
        return Forecast(years, mean, ci[:, 0], ci[:, 1], f"arima{best.model.order}")
    else:
        raise ValueError(model)
    return Forecast(years, np.asarray(mean, float), mean - half, mean + half, model)


def backtest(y: pd.Series, model: str, origins: int, metric: str) -> float:
    """Mean one-step-ahead error over the last `origins` years (expanding window)."""
    y = y.dropna().sort_index().astype(float)
    errs = []
    for k in range(origins, 0, -1):
        train, actual = y.iloc[:-k], float(y.iloc[-k])
        if len(train) < 6:
            continue
        pred = float(fit_predict(train, 1, model).mean[0])
        errs.append(abs(pred - actual) / abs(actual) * 100 if metric == "mape" else abs(pred - actual))
    return float(np.mean(errs)) if errs else float("nan")


def select_and_forecast(y: pd.Series, h: int, metric: str, origins: int, interval: float = 0.80) -> tuple[Forecast, dict]:
    scores = {m: backtest(y, m, origins, metric) for m in MODELS}
    valid = {m: s for m, s in scores.items() if not math.isnan(s)}
    best = min(valid, key=valid.get) if valid else "naive"
    fc = fit_predict(y, h, best, interval)
    naive = scores.get("naive", float("nan"))
    report = {
        "metric": metric.upper(),
        "chosen": fc.model,
        "error": round(valid.get(best, float("nan")), 4),
        "naive_error": round(naive, 4),
        "improvement_vs_naive_pct": round((1 - valid[best] / naive) * 100, 1) if valid and naive and naive > 0 else None,
        "all": {m: round(s, 4) for m, s in scores.items()},
        "last_actual_year": int(y.dropna().index.max()),
        "n_years": int(y.notna().sum()),
    }
    return fc, report
