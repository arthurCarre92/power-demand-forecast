"""Walk-forward backtest with an expanding window and one fold per month.

Each fold trains on everything strictly before the month and predicts the month.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from power_forecast.modeling.models import select_features
from power_forecast.transform.features import BENCHMARK, TARGET

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Fold:
    test_start: pd.Timestamp  # inclusive; training uses everything strictly before
    test_end: pd.Timestamp  # exclusive

    @property
    def label(self) -> str:
        return self.test_start.strftime("%Y-%m")


def monthly_folds(test_start: pd.Timestamp, data_end: pd.Timestamp) -> list[Fold]:
    starts = pd.date_range(test_start, data_end, freq="MS", inclusive="left")
    return [Fold(s, min(s + pd.offsets.MonthBegin(1), data_end)) for s in starts]


def run_backtest(
    gold: pd.DataFrame, factories: dict[str, Callable], folds: list[Fold]
) -> pd.DataFrame:
    """Return a long table: ts_utc, fold, model, y_true, y_pred (one row per model and hour).

    The RTE day-ahead forecast is added as an extra model, ``rte_official``.
    """
    out = []
    for fold in folds:
        train = gold[gold["ts_utc"] < fold.test_start]
        test = gold[(gold["ts_utc"] >= fold.test_start) & (gold["ts_utc"] < fold.test_end)]
        if test.empty:
            continue
        assert train["ts_utc"].max() < test["ts_utc"].min(), "temporal leakage"
        log.info("fold %s: train=%d rows, test=%d rows", fold.label, len(train), len(test))

        for name, factory in factories.items():
            model = factory().fit(select_features(train), train[TARGET])
            out.append(_frame(test, fold, name, model.predict(select_features(test))))

        bench = test.dropna(subset=[BENCHMARK])
        out.append(_frame(bench, fold, "rte_official", bench[BENCHMARK].to_numpy()))
    return pd.concat(out, ignore_index=True)


def _frame(test: pd.DataFrame, fold: Fold, model: str, y_pred) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ts_utc": test["ts_utc"].to_numpy(),
            "hour_local": test["hour_local"].to_numpy(),
            "fold": fold.label,
            "model": model,
            "y_true": test[TARGET].to_numpy(),
            "y_pred": y_pred,
        }
    )
