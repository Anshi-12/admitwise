# forecasting/ — cost and currency forecasts (Person 1)

Forecasts consumer price inflation and exchange rates on **real World Bank data** (2000 onward) for the US, Canada, the UK, Germany, Australia and India, then projects every program's yearly cost to the enrollment year in USD and INR.

```bash
pip install -r forecasting/requirements.txt
python -m forecasting.run            # downloads World Bank data on the first run
python -m pytest forecasting/tests   # offline tests
```

**Models.** For each series, five candidates are backtested one step ahead over the last 6 years (expanding window): naive, drift, long-run mean, damped Holt exponential smoothing, and a small ARIMA grid chosen by AIC. The lowest error wins (MAE for inflation in % points, MAPE for exchange rates) and is refit on all data, with an 80% forecast range.

**Cost projection.** Tuition and living costs (base year 2026) grow with the country's forecast inflation and are converted at forecast exchange rates. Assumption: costs rise with consumer prices.

| Output (`forecasting/output/`) | Used by |
| --- | --- |
| `forecasts.csv` | Program detail charts (program costs; country inflation and rupee rates) |
| `forecast_costs.json` | Knowledge-based filter and `HybridRecommender.rank(forecast_costs=...)` |
| `backtest.json`, `summary.md` | Evaluation page and the report |

Settings (base year, target years, countries) are in `forecasting/config.py`.
