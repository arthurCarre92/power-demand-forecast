"""Candidate models. All follow the scikit-learn ``fit`` / ``predict`` interface."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from power_forecast.transform.features import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES


class SeasonalNaive(BaseEstimator, RegressorMixin):
    """Predicts the load of the same hour one week earlier."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> SeasonalNaive:  # noqa: N803
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        return X["lag_168h"].to_numpy(dtype=float)


def make_ridge(alpha: float = 1.0) -> Pipeline:
    """Ridge regression with one-hot calendar features."""
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ]
    )
    return Pipeline([("pre", pre), ("model", Ridge(alpha=alpha))])


def make_gbm(random_state: int = 42, **params: Any) -> HistGradientBoostingRegressor:
    """Histogram gradient boosting with native categorical features."""
    return HistGradientBoostingRegressor(
        loss="squared_error",
        categorical_features=CATEGORICAL_FEATURES,
        early_stopping=False,
        random_state=random_state,
        **params,
    )


def model_factories(random_state: int, gbm_params: dict[str, Any]) -> dict[str, Callable]:
    """One factory per model, so that each fold starts from an unfitted estimator."""
    return {
        "seasonal_naive": SeasonalNaive,
        "ridge": make_ridge,
        "gbm": lambda: make_gbm(random_state=random_state, **gbm_params),
    }


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    return df[FEATURES]
