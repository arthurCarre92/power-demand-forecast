import numpy as np
import pandas as pd
import pytest

from power_forecast.transform.silver import build_consumption, build_national_weather


def _raw(rows):
    return pd.DataFrame(rows, columns=["date_heure", "consommation", "prevision_j1"], dtype=str)


def test_subhourly_rows_are_averaged_to_hourly_utc():
    raw = _raw(
        [
            ("2024-01-01T01:00:00+01:00", "50000", "51000"),  # = 00:00 UTC
            ("2024-01-01T00:15:00+00:00", "", "51200"),  # quarter-hour without load
            ("2024-01-01T00:30:00+00:00", "52000", "51400"),
            ("2024-01-01T01:00:00+00:00", "53000", "53000"),
        ]
    )
    out = build_consumption(raw)
    assert list(out["ts_utc"]) == [
        pd.Timestamp("2024-01-01 00:00"),
        pd.Timestamp("2024-01-01 01:00"),
    ]
    assert out["ts_utc"].dt.tz is None  # naive UTC convention
    assert out.loc[0, "consumption_mw"] == pytest.approx(51_000)
    assert out.loc[0, "rte_forecast_d1_mw"] == pytest.approx(51_200)


def test_non_numeric_values_become_nan_not_errors():
    raw = _raw([("2024-01-01T00:00:00+00:00", "ND", "x"), ("2024-01-01T01:00:00+00:00", "1", "1")])
    out = build_consumption(raw, max_gap_hours=0)
    assert np.isnan(out.loc[0, "consumption_mw"])


def test_duplicates_are_removed():
    raw = _raw(
        [
            ("2024-01-01T00:00:00+00:00", "1", "1"),
            ("2024-01-01T00:00:00+00:00", "1", "1"),
            ("2024-01-01T01:00:00+00:00", "3", "3"),
        ]
    )
    out = build_consumption(raw)
    assert out["ts_utc"].is_unique and len(out) == 2


def test_short_gaps_interpolated_long_gaps_kept():
    ts = pd.date_range("2024-01-01", periods=12, freq="h", tz="UTC")
    values = [10, None, None, 40, 50, None, None, None, None, None, 110, 120]
    raw = _raw(
        [(t.isoformat(), "" if v is None else str(v), "0") for t, v in zip(ts, values, strict=True)]
    )
    out = build_consumption(raw, max_gap_hours=3)
    assert out.loc[1:2, "consumption_mw"].tolist() == pytest.approx([20, 30])
    assert out.loc[1:2, "is_imputed"].all()
    assert out.loc[5:9, "consumption_mw"].isna().all()  # 5-hour gap: too long, left visible
    assert not out.loc[5:9, "is_imputed"].any()


def test_national_weather_is_population_weighted_and_robust_to_missing_city():
    long = pd.DataFrame(
        {
            "ts_utc": pd.to_datetime(["2024-01-01 00:00"] * 2 + ["2024-01-01 01:00"] * 2),
            "city": ["Paris", "Nice"] * 2,
            "weight": [3.0, 1.0] * 2,
            "temperature_2m": [0.0, 12.0, 4.0, np.nan],
        }
    )
    out = build_national_weather(long, ("temperature_2m",))
    assert out["temperature_2m"].tolist() == pytest.approx([3.0, 4.0])
