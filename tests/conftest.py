"""Synthetic fixtures (no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from power_forecast.config import QualityRules


@pytest.fixture
def rules() -> QualityRules:
    return QualityRules(
        min_hourly_completeness=0.99,
        consumption_range_mw=(25_000, 105_000),
        temperature_range_c=(-25, 45),
        max_interpolated_gap_hours=3,
    )


def synthetic_hourly(
    start: str = "2024-01-01", days: int = 60, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Consumption driven by temperature + daily/weekly cycles."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=days * 24, freq="h")
    hours = np.arange(len(ts))
    temp = 8 + 6 * np.sin(2 * np.pi * hours / 24) + rng.normal(0, 1, len(ts))
    load = (
        55_000
        + 1_500 * np.maximum(15 - temp, 0)
        + 6_000 * np.sin(2 * np.pi * (hours - 6) / 24)
        - 4_000 * (ts.day_of_week >= 5)
        + rng.normal(0, 500, len(ts))
    )
    consumption = pd.DataFrame(
        {
            "ts_utc": ts,
            "consumption_mw": load,
            "rte_forecast_d1_mw": load + rng.normal(0, 800, len(ts)),
            "is_imputed": False,
        }
    )
    weather = pd.DataFrame(
        {
            "ts_utc": ts,
            "temperature_2m": temp,
            "cloud_cover": rng.uniform(0, 100, len(ts)),
            "wind_speed_10m": rng.uniform(0, 30, len(ts)),
            "shortwave_radiation": np.clip(400 * np.sin(2 * np.pi * (hours - 6) / 24), 0, None),
        }
    )
    return consumption, weather


@pytest.fixture
def hourly_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    return synthetic_hourly()
