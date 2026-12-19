"""Forecast accuracy metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute percentage error, in %."""
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)


def bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean signed error (MW). Positive = the model over-forecasts."""
    return float(np.mean(y_pred - y_true))


def score(y_true, y_pred) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return {
        "mae_mw": mae(y_true, y_pred),
        "rmse_mw": rmse(y_true, y_pred),
        "mape_pct": mape(y_true, y_pred),
        "bias_mw": bias(y_true, y_pred),
        "n": int(len(y_true)),
    }


def score_by(preds: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Scores of a long prediction table (columns: model, y_true, y_pred, ...) per group."""
    rows = []
    for keys, g in preds.groupby(by, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        rows.append({**dict(zip(by, keys, strict=True)), **score(g["y_true"], g["y_pred"])})
    return pd.DataFrame(rows)
