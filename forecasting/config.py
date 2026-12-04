"""Settings for the forecasting pipeline (Person 1)."""
from __future__ import annotations

from pathlib import Path

FORECAST_DIR = Path(__file__).resolve().parent
REPO_ROOT = FORECAST_DIR.parent
RAW_FILE = FORECAST_DIR / "data" / "worldbank.csv"
OUT_DIR = FORECAST_DIR / "output"
FORECASTS_CSV = OUT_DIR / "forecasts.csv"
FORECAST_COSTS_JSON = OUT_DIR / "forecast_costs.json"
BACKTEST_JSON = OUT_DIR / "backtest.json"
SUMMARY_MD = OUT_DIR / "summary.md"

# App country code -> (World Bank ISO3, currency)
COUNTRIES = {
    "US": ("USA", "USD"),
    "Canada": ("CAN", "CAD"),
    "UK": ("GBR", "GBP"),
    "Germany": ("DEU", "EUR"),
    "Australia": ("AUS", "AUD"),
    "India": ("IND", "INR"),  # the student's home currency, for INR cost projections
}
ISO3_TO_APP = {iso: app for app, (iso, _) in COUNTRIES.items()}

# World Bank indicators (World Development Indicators, annual)
INDICATORS = {
    "inflation_pct": "FP.CPI.TOTL.ZG",  # consumer price inflation, % per year
    "lcu_per_usd": "PA.NUS.FCRF",       # official exchange rate, local currency per USD, period average
}

START_YEAR = 2000
BASE_YEAR = 2026            # the year the program table's tuition and living costs refer to
TARGET_YEARS = [2027, 2028]  # enrollment year and the year after
ENROLL_YEAR = TARGET_YEARS[0]
HISTORY_FROM = 2010          # history shown in the app charts
INTERVAL = 0.80              # forecast interval coverage (80%)
BACKTEST_ORIGINS = 6         # rolling-origin evaluation: last N years, one-step-ahead
