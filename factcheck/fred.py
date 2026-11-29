"""Download and cache FRED series, and answer simple questions about them.

All math happens here in plain Python, never inside the language model.
The model decides *what* to look up; this module does the looking and the
arithmetic, so every number in a verdict can be traced to a data point.
"""

from __future__ import annotations

import io
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from . import catalog

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache" / "fred"
CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={id}"


class DataError(Exception):
    """The data needed to check a claim isn't available."""


def load(series_id: str, refresh: bool = False) -> pd.Series:
    """Return a series as a date-indexed pandas Series in the catalog's units."""
    spec = catalog.get(series_id)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{series_id}.csv"
    if refresh or not path.exists():
        text = None
        for attempt in range(4):
            try:
                r = requests.get(CSV_URL.format(id=series_id), timeout=30)
                if r.status_code == 200 and r.text.startswith("observation_date"):
                    text = r.text
                    break
            except requests.RequestException:
                pass
            time.sleep(2 ** attempt)
        if text is None:
            raise DataError(f"Could not download {series_id} from FRED")
        path.write_text(text)
    df = pd.read_csv(path, parse_dates=["observation_date"])
    s = pd.to_numeric(df.iloc[:, 1], errors="coerce")  # FRED marks gaps with "."
    s.index = df["observation_date"]
    s = s.dropna() * spec.scale
    s.name = series_id
    return s


@dataclass
class Point:
    period: date
    value: float


def _to_ts(d: date | str) -> pd.Timestamp:
    return pd.Timestamp(d)


def available_as_of(series_id: str, as_of: date | str) -> pd.Series:
    """Only the observations that had been published by `as_of`.

    FRED dates a monthly value by the first day of the month, but that number
    comes out weeks later. A politician speaking on Feb 3 has January's jobs
    report at best, so we drop periods that ended less than the usual
    publication lag before the speech.
    """
    spec = catalog.get(series_id)
    s = load(series_id)
    cutoff = _to_ts(as_of) - timedelta(days=spec.lag_days)
    period_end = _period_end(s.index, spec.freq)
    return s[period_end <= cutoff]


def _period_end(idx: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    if freq == "weekly":
        return idx  # FRED dates weekly gas prices by the survey day itself
    if freq == "monthly":
        return idx + pd.offsets.MonthEnd(0)
    if freq == "quarterly":
        return idx + pd.offsets.QuarterEnd(0)
    if freq == "annual":
        # Fiscal-year series (FYFSD) are dated on Sep 30 already.
        return pd.DatetimeIndex([d if d.month != 1 else d + pd.offsets.YearEnd(0) for d in idx])
    raise ValueError(freq)


def value_at(series_id: str, when: date | str, as_of: date | str | None = None) -> Point:
    """Value for the period containing `when` (or the closest earlier one)."""
    s = available_as_of(series_id, as_of) if as_of else load(series_id)
    s = s[s.index <= _to_ts(when)]
    if s.empty:
        raise DataError(f"{series_id} has no data on or before {when}")
    return Point(s.index[-1].date(), float(s.iloc[-1]))


def latest(series_id: str, as_of: date | str) -> Point:
    s = available_as_of(series_id, as_of)
    if s.empty:
        raise DataError(f"{series_id} had no published data by {as_of}")
    return Point(s.index[-1].date(), float(s.iloc[-1]))


def window(series_id: str, start: date | str, end: date | str, as_of: date | str | None = None) -> pd.Series:
    s = available_as_of(series_id, as_of) if as_of else load(series_id)
    w = s[(s.index >= _to_ts(start)) & (s.index <= _to_ts(end))]
    if w.empty:
        raise DataError(f"{series_id} has no data between {start} and {end}")
    return w


def annual_average(series_id: str, year: int) -> float:
    s = load(series_id)
    y = s[s.index.year == year]
    if y.empty:
        raise DataError(f"{series_id} has no data for {year}")
    return float(y.mean())
