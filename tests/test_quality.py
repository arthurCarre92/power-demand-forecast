import pandas as pd
import pytest

from power_forecast.transform import quality


def test_clean_data_passes(hourly_data, rules):
    consumption, weather = hourly_data
    results = quality.consumption_checks(consumption, rules) + quality.weather_checks(
        weather, rules
    )
    assert all(r.passed for r in results), [r for r in results if not r.passed]
    quality.enforce(results)  # does not raise


def test_duplicate_timestamp_blocks_pipeline(hourly_data, rules, tmp_path):
    consumption, _ = hourly_data
    broken = pd.concat([consumption, consumption.iloc[[10]]], ignore_index=True)
    results = quality.consumption_checks(broken, rules)
    with pytest.raises(quality.DataQualityError, match="unique_timestamps"):
        quality.enforce(results, tmp_path / "report.json")
    assert (tmp_path / "report.json").exists()  # report written even on failure


def test_out_of_range_load_is_detected(hourly_data, rules):
    consumption, _ = hourly_data
    consumption.loc[5, "consumption_mw"] = 500_000
    result = quality.check_range(consumption, "consumption_mw", "t", *rules.consumption_range_mw)
    assert not result.passed and "1 values" in result.details


def test_warnings_do_not_block(hourly_data, rules):
    consumption, _ = hourly_data
    consumption["is_imputed"] = True  # 100 % imputed -> warning only
    results = quality.consumption_checks(consumption, rules)
    assert any(not r.passed and r.severity == "warning" for r in results)
    quality.enforce(results)


def test_missing_hour_breaks_regular_index(hourly_data, rules):
    consumption, _ = hourly_data
    result = quality.check_regular_hourly_index(consumption.drop(index=20), "t")
    assert not result.passed
