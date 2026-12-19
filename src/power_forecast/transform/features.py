"""Gold layer: feature table built in DuckDB.

The forecast for D+1 is issued at noon on D, when the last observed load is around D 11:00.
Load features therefore use lags of 48 h or more (lag_48h, lag_168h, 24 h mean ending 48 h
before the target).
"""

from __future__ import annotations

import logging
from datetime import date, timedelta

import duckdb
import holidays
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

TARGET = "consumption_mw"
BENCHMARK = "rte_forecast_d1_mw"
CATEGORICAL_FEATURES = ["hour_local", "day_of_week", "month"]
NUMERIC_FEATURES = [
    "is_weekend",
    "is_holiday",
    "is_bridge_day",
    "is_christmas_break",
    "doy_sin",
    "doy_cos",
    "temperature_2m",
    "temp_mean_24h",
    "temp_mean_72h",
    "heating_degrees",
    "cooling_degrees",
    "cloud_cover",
    "wind_speed_10m",
    "shortwave_radiation",
    "lag_48h",
    "lag_168h",
    "mean_24h_lag_48h",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

HEATING_THRESHOLD_C = 15.0
COOLING_THRESHOLD_C = 22.0


def build_calendar(ts_utc: pd.Series, tz: str) -> pd.DataFrame:
    """Calendar features computed in *local* time (DST-aware)."""
    local = ts_utc.dt.tz_localize("UTC").dt.tz_convert(tz)
    local_date = local.dt.date
    years = range(local.dt.year.min(), local.dt.year.max() + 1)
    fr_holidays = holidays.France(years=years)

    is_holiday = local_date.map(lambda d: d in fr_holidays)
    is_bridge = local_date.map(lambda d: _is_bridge_day(d, fr_holidays))
    doy = local.dt.day_of_year
    month, day = local.dt.month, local.dt.day
    return pd.DataFrame(
        {
            "ts_utc": ts_utc.values,
            "hour_local": local.dt.hour.values,
            "day_of_week": local.dt.day_of_week.values,
            "month": month.values,
            "is_weekend": (local.dt.day_of_week >= 5).astype(int).values,
            "is_holiday": is_holiday.astype(int).values,
            "is_bridge_day": is_bridge.astype(int).values,
            "is_christmas_break": (((month == 12) & (day >= 24)) | ((month == 1) & (day <= 1)))
            .astype(int)
            .values,
            "doy_sin": np.sin(2 * np.pi * doy / 365.25).values,
            "doy_cos": np.cos(2 * np.pi * doy / 365.25).values,
        }
    )


def _is_bridge_day(d: date, fr_holidays: holidays.HolidayBase) -> bool:
    """'Faire le pont': a Monday before a Tuesday holiday or a Friday after a Thursday one."""
    if d in fr_holidays:
        return False
    if d.weekday() == 0:
        return (d + timedelta(days=1)) in fr_holidays
    if d.weekday() == 4:
        return (d - timedelta(days=1)) in fr_holidays
    return False


FEATURE_SQL = f"""
CREATE OR REPLACE TABLE gold_features AS
WITH load AS (
    SELECT
        ts_utc,
        consumption_mw,
        rte_forecast_d1_mw,
        AVG(consumption_mw) OVER (
            ORDER BY ts_utc RANGE BETWEEN INTERVAL 23 HOUR PRECEDING AND CURRENT ROW
        ) AS mean_24h
    FROM silver_consumption
),
weather AS (
    SELECT
        ts_utc,
        temperature_2m,
        cloud_cover,
        wind_speed_10m,
        shortwave_radiation,
        AVG(temperature_2m) OVER (
            ORDER BY ts_utc RANGE BETWEEN INTERVAL 23 HOUR PRECEDING AND CURRENT ROW
        ) AS temp_mean_24h,
        AVG(temperature_2m) OVER (
            ORDER BY ts_utc RANGE BETWEEN INTERVAL 71 HOUR PRECEDING AND CURRENT ROW
        ) AS temp_mean_72h
    FROM silver_weather
)
SELECT
    t.ts_utc,
    cal.* EXCLUDE (ts_utc),
    w.* EXCLUDE (ts_utc),
    GREATEST({HEATING_THRESHOLD_C} - w.temperature_2m, 0) AS heating_degrees,
    GREATEST(w.temperature_2m - {COOLING_THRESHOLD_C}, 0) AS cooling_degrees,
    l48.consumption_mw  AS lag_48h,
    l168.consumption_mw AS lag_168h,
    l48.mean_24h        AS mean_24h_lag_48h,
    t.rte_forecast_d1_mw,
    t.consumption_mw
FROM load AS t
JOIN weather  AS w   USING (ts_utc)
JOIN calendar AS cal USING (ts_utc)
LEFT JOIN load AS l48  ON l48.ts_utc  = t.ts_utc - INTERVAL 48 HOUR
LEFT JOIN load AS l168 ON l168.ts_utc = t.ts_utc - INTERVAL 168 HOUR
WHERE t.consumption_mw IS NOT NULL
  AND l168.consumption_mw IS NOT NULL
  AND l48.consumption_mw IS NOT NULL
  AND w.temperature_2m IS NOT NULL
ORDER BY t.ts_utc
"""


def build_features(
    con: duckdb.DuckDBPyConnection,
    consumption: pd.DataFrame,
    weather: pd.DataFrame,
    tz: str,
) -> pd.DataFrame:
    """Materialise ``gold_features`` in the warehouse and return it as a DataFrame."""
    calendar = build_calendar(consumption["ts_utc"], tz)
    con.register("silver_consumption", consumption)
    con.register("silver_weather", weather)
    con.register("calendar", calendar)
    try:
        con.execute(FEATURE_SQL)
    finally:
        for view in ("silver_consumption", "silver_weather", "calendar"):
            con.unregister(view)
    gold = con.execute("SELECT * FROM gold_features").df()
    log.info("gold: %d rows x %d columns", *gold.shape)
    return gold
