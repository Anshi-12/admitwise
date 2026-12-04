"""Download annual indicators from the World Bank API (free, no key).

    python -m forecasting.worldbank      # refresh forecasting/data/worldbank.csv
"""
from __future__ import annotations

import sys

import pandas as pd
import requests

from . import config

API = "https://api.worldbank.org/v2/country/{countries}/indicator/{indicator}"


def fetch_indicator(indicator: str, iso3: list[str], start: int, end: int) -> pd.DataFrame:
    url = API.format(countries=";".join(iso3), indicator=indicator)
    params = {"format": "json", "date": f"{start}:{end}", "per_page": 5000}
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    payload = r.json()
    if not isinstance(payload, list) or len(payload) < 2 or payload[1] is None:
        raise RuntimeError(f"Unexpected World Bank response for {indicator}: {str(payload)[:200]}")
    rows = [
        {"iso3": d.get("countryiso3code") or d["country"]["id"], "year": int(d["date"]), "value": d["value"]}
        for d in payload[1]
        if d.get("value") is not None
    ]
    return pd.DataFrame(rows)


def download(start: int = config.START_YEAR, end: int = 2030) -> pd.DataFrame:
    iso3 = [iso for iso, _ in config.COUNTRIES.values()]
    frames = []
    for name, code in config.INDICATORS.items():
        df = fetch_indicator(code, iso3, start, end)
        # Germany reports the euro rate under the euro area aggregate on some vintages.
        if name == "lcu_per_usd" and df[df["iso3"] == "DEU"].empty:
            emu = fetch_indicator(code, ["EMU"], start, end)
            emu["iso3"] = "DEU"
            df = pd.concat([df, emu])
        df["series"] = name
        frames.append(df)
        print(f"  {code}: {len(df)} observations")
    out = pd.concat(frames, ignore_index=True)
    out["country"] = out["iso3"].map(config.ISO3_TO_APP)
    out = out.dropna(subset=["country"]).sort_values(["series", "country", "year"])
    config.RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
    out[["series", "country", "iso3", "year", "value"]].to_csv(config.RAW_FILE, index=False)
    return out


def load(refresh: bool = False) -> pd.DataFrame:
    if refresh or not config.RAW_FILE.exists():
        print("Downloading World Bank data ...")
        download()
    return pd.read_csv(config.RAW_FILE)


if __name__ == "__main__":
    download()
    print(f"Saved {config.RAW_FILE}")
    sys.exit(0)
