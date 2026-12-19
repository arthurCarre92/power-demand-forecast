from datetime import date

import duckdb
import holidays
import pandas as pd
import pytest

from power_forecast.transform.features import (
    FEATURES,
    _is_bridge_day,
    build_calendar,
    build_features,
)


@pytest.fixture
def gold(hourly_data):
    consumption, weather = hourly_data
    with duckdb.connect() as con:
        return build_features(con, consumption, weather, "Europe/Paris"), consumption


def test_all_model_features_are_present(gold):
    df, _ = gold
    assert set(FEATURES) <= set(df.columns)
    assert df[FEATURES].notna().all().all()


def test_lags_use_only_information_available_at_forecast_time(gold):
    """No leakage: lag_48h at t must equal the load observed exactly 48 h earlier."""
    df, consumption = gold
    load = consumption.set_index("ts_utc")["consumption_mw"]
    row = df.iloc[100]
    assert row["lag_48h"] == pytest.approx(load[row["ts_utc"] - pd.Timedelta(hours=48)])
    assert row["lag_168h"] == pytest.approx(load[row["ts_utc"] - pd.Timedelta(hours=168)])
    window = load[row["ts_utc"] - pd.Timedelta(hours=71) : row["ts_utc"] - pd.Timedelta(hours=48)]
    assert row["mean_24h_lag_48h"] == pytest.approx(window.mean())


def test_first_week_dropped_because_lag_168h_unknown(gold):
    df, consumption = gold
    assert df["ts_utc"].min() == consumption["ts_utc"].min() + pd.Timedelta(hours=168)


def test_heating_degrees(gold):
    df, _ = gold
    expected = (15 - df["temperature_2m"]).clip(lower=0)
    assert df["heating_degrees"].to_numpy() == pytest.approx(expected.to_numpy())


def test_calendar_is_dst_aware():
    # 2024-03-31 01:00 UTC: clocks jump from 02:00 to 03:00 in Paris.
    ts = pd.Series(pd.to_datetime(["2024-03-31 00:00", "2024-03-31 01:00", "2024-07-14 10:00"]))
    cal = build_calendar(ts, "Europe/Paris")
    assert cal["hour_local"].tolist() == [1, 3, 12]
    assert cal["is_holiday"].tolist() == [0, 0, 1]  # 14 July = Bastille Day


def test_bridge_days():
    fr = holidays.France(years=2024)
    assert _is_bridge_day(date(2024, 5, 10), fr)  # Friday after Ascension Thursday
    assert not _is_bridge_day(date(2024, 5, 9), fr)  # the holiday itself
    assert not _is_bridge_day(date(2024, 5, 13), fr)  # ordinary Monday
