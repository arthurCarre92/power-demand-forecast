import duckdb
import numpy as np
import pandas as pd
import pytest

from power_forecast.modeling.backtest import monthly_folds, run_backtest
from power_forecast.modeling.metrics import score, score_by
from power_forecast.modeling.models import model_factories
from power_forecast.transform.features import build_features
from tests.conftest import synthetic_hourly


def test_metrics_on_known_values():
    s = score([100, 200], [110, 180])
    assert s["mae_mw"] == pytest.approx(15)
    assert s["rmse_mw"] == pytest.approx(np.sqrt((100 + 400) / 2))
    assert s["mape_pct"] == pytest.approx((10 + 10) / 2)
    assert s["bias_mw"] == pytest.approx(-5)


def test_monthly_folds_are_contiguous_and_bounded():
    folds = monthly_folds(pd.Timestamp("2025-11-01"), pd.Timestamp("2026-02-15"))
    assert [f.label for f in folds] == ["2025-11", "2025-12", "2026-01", "2026-02"]
    assert folds[-1].test_end == pd.Timestamp("2026-02-15")
    assert all(a.test_end == b.test_start for a, b in zip(folds, folds[1:], strict=False))


@pytest.fixture(scope="module")
def backtest_preds():
    consumption, weather = synthetic_hourly(start="2024-01-01", days=120)
    with duckdb.connect() as con:
        gold = build_features(con, consumption, weather, "Europe/Paris")
    folds = monthly_folds(pd.Timestamp("2024-03-01"), pd.Timestamp("2024-04-29"))
    factories = model_factories(42, {"max_iter": 50, "learning_rate": 0.1})
    return run_backtest(gold, factories, folds)


def test_backtest_outputs_every_model_on_every_fold(backtest_preds):
    counts = backtest_preds.groupby(["fold", "model"]).size().unstack()
    assert set(counts.columns) == {"seasonal_naive", "ridge", "gbm", "rte_official"}
    assert list(counts.index) == ["2024-03", "2024-04"]
    assert counts.notna().all().all()


def test_learned_models_beat_naive_baseline_on_learnable_signal(backtest_preds):
    mape = score_by(backtest_preds, ["model"]).set_index("model")["mape_pct"]
    assert mape["gbm"] < mape["seasonal_naive"]
    assert mape["ridge"] < mape["seasonal_naive"]
