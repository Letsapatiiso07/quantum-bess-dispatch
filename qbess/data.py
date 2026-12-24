"""Download and clean GB half-hourly power prices from Elexon.

The prices are Elexon's Market Index Data (MID) from the APX/EPEX provider:
a volume-weighted average price of short-term power trades for each
half-hour settlement period, in GBP/MWh.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

URL = "https://data.elexon.co.uk/bmrs/api/v1/datasets/MID/stream"
PROVIDER = "APXMIDP"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PRICE_FILE = DATA_DIR / "gb_mid_apx_prices.csv"


def fetch_month(year: int, month: int) -> pd.DataFrame:
    start = pd.Timestamp(year=year, month=month, day=1, tz="UTC")
    end = start + pd.offsets.MonthBegin(1)
    params = {
        "from": start.strftime("%Y-%m-%dT%H:%MZ"),
        "to": end.strftime("%Y-%m-%dT%H:%MZ"),
        "dataProviders": PROVIDER,
    }
    for attempt in range(4):
        try:
            r = requests.get(URL, params=params, timeout=60)
            r.raise_for_status()
            return pd.DataFrame(r.json())
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


def download(years=(2024, 2025)) -> pd.DataFrame:
    frames = [fetch_month(y, m) for y in years for m in range(1, 13)]
    df = pd.concat(frames, ignore_index=True)
    df = df[df["dataProvider"] == PROVIDER]
    df = df[["startTime", "settlementDate", "settlementPeriod", "price", "volume"]]
    df = df.drop_duplicates("startTime").sort_values("startTime")
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(PRICE_FILE, index=False)
    return df


def load_prices() -> pd.DataFrame:
    """Half-hourly prices indexed by UTC start time, with a local date column."""
    df = pd.read_csv(PRICE_FILE)
    df["start_utc"] = pd.to_datetime(df["startTime"], utc=True)
    df["local"] = df["start_utc"].dt.tz_convert("Europe/London")
    df["date"] = df["local"].dt.date
    return df.set_index("start_utc").sort_index()


def daily_matrix(df: pd.DataFrame, year: int) -> tuple[list, np.ndarray, dict]:
    """Return (dates, prices[days, 48], report) for complete 48-period days.

    Periods with zero traded volume carry a price of 0 that is not a real
    price, so they are filled by linear interpolation in time. Clock-change
    days (46 or 50 periods) are left out so every day has 48 periods.
    """
    d = df[df["local"].dt.year == year].copy()
    zero_vol = d["volume"] <= 0
    d.loc[zero_vol, "price"] = np.nan
    d["price"] = d["price"].interpolate(limit_direction="both")
    counts = d.groupby("date").size()
    full = counts[counts == 48].index
    dates = sorted(full)
    mat = np.vstack([d.loc[d["date"] == day, "price"].to_numpy() for day in dates])
    report = {
        "year": year,
        "periods": int(len(d)),
        "zero_volume_filled": int(zero_vol.sum()),
        "days_kept": len(dates),
        "days_dropped": sorted(str(x) for x in counts[counts != 48].index),
    }
    return dates, mat, report


def block_prices(day_prices: np.ndarray, block_hours: float = 2.0) -> np.ndarray:
    """Average half-hourly prices into blocks (2-hour blocks give 12 per day)."""
    per = int(block_hours * 2)
    return day_prices.reshape(-1, per).mean(axis=1)


if __name__ == "__main__":
    out = download()
    print(len(out), "rows written to", PRICE_FILE)
