"""Silver layer: typed, deduplicated, hourly, gap-controlled time series in UTC.

Convention: every timestamp column is named ``ts_utc`` and is a *naive* datetime that
represents UTC. Local time (Europe/Paris, with DST) is only derived in the gold layer.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def read_eco2mix_bronze(files: list[Path]) -> pd.DataFrame:
    if not files:
        raise FileNotFoundError("No eco2mix bronze files found: run the `ingest` step first")
    frames = [pd.read_csv(f, encoding="utf-8-sig", dtype=str) for f in sorted(files)]
    return pd.concat(frames, ignore_index=True)


def build_consumption(raw: pd.DataFrame, max_gap_hours: int = 3) -> pd.DataFrame:
    """Raw eCO2mix rows (15/30-min, string-typed) -> hourly UTC series.

    * ``consumption_mw``: realised national load (hourly mean of sub-hourly values)
    * ``rte_forecast_d1_mw``: RTE's own day-ahead forecast, kept as a *benchmark only*
    * ``is_imputed``: True where a short gap was linearly interpolated
    """
    df = raw.rename(
        columns={
            "date_heure": "ts_utc",
            "consommation": "consumption_mw",
            "prevision_j1": "rte_forecast_d1_mw",
        }
    )[["ts_utc", "consumption_mw", "rte_forecast_d1_mw"]].copy()

    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True).dt.tz_convert(None)
    for col in ("consumption_mw", "rte_forecast_d1_mw"):
        df[col] = pd.to_numeric(df[col], errors="coerce")  # "ND" and blanks -> NaN

    n_dupes = int(df.duplicated("ts_utc").sum())
    if n_dupes:
        log.warning("consumption: dropping %d duplicated timestamps", n_dupes)
        df = df.drop_duplicates("ts_utc", keep="last")

    # source is half-hourly or quarter-hourly depending on the period
    hourly = df.set_index("ts_utc").sort_index().resample("1h").mean()
    return _fill_short_gaps(hourly, "consumption_mw", max_gap_hours).reset_index()


def _fill_short_gaps(df: pd.DataFrame, col: str, max_gap_hours: int) -> pd.DataFrame:
    """Interpolate gaps of at most ``max_gap_hours``; longer gaps stay NaN (and are reported)."""
    out = df.copy()
    missing = out[col].isna()
    run_id = (missing != missing.shift()).cumsum()
    run_len = missing.groupby(run_id).transform("sum")
    fillable = missing & (run_len <= max_gap_hours)

    interpolated = out[col].interpolate(method="time", limit_area="inside")
    out[col] = out[col].where(~fillable, interpolated)
    out["is_imputed"] = fillable & out[col].notna()
    return out


def read_weather_bronze(files: list[Path]) -> pd.DataFrame:
    """Flatten Open-Meteo JSON (one object per city) into a long table."""
    if not files:
        raise FileNotFoundError("No weather bronze files found: run the `ingest` step first")
    rows = []
    for f in sorted(files):
        for loc in json.loads(f.read_text()):
            city = pd.DataFrame(loc["hourly"])
            city["city"] = loc["city"]
            city["weight"] = float(loc["weight"])
            rows.append(city)
    long = pd.concat(rows, ignore_index=True).rename(columns={"time": "ts_utc"})
    long["ts_utc"] = pd.to_datetime(long["ts_utc"])  # API was queried in GMT
    return long


def build_national_weather(long: pd.DataFrame, variables: tuple[str, ...]) -> pd.DataFrame:
    """Population-weighted average over the cities, re-normalised when a city is missing."""
    long = long.drop_duplicates(["ts_utc", "city"], keep="last")
    out = {}
    for var in variables:
        valid = long[var].notna()
        w = long["weight"].where(valid, 0.0)
        num = (long[var].fillna(0.0) * w).groupby(long["ts_utc"]).sum()
        den = w.groupby(long["ts_utc"]).sum()
        out[var] = (num / den.replace(0.0, np.nan)).rename(var)
    national = pd.concat(out.values(), axis=1).sort_index()
    national = national.asfreq("1h")  # make gaps explicit
    national.index.name = "ts_utc"
    return national.reset_index()
