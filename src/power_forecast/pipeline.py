"""Pipeline stages. Each stage reads the previous layer from disk and writes the next one."""

from __future__ import annotations

import json
import logging
import platform
from datetime import datetime, timezone

import duckdb
import joblib
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance

from power_forecast import __version__, reporting
from power_forecast.config import Settings
from power_forecast.ingestion import eco2mix, weather
from power_forecast.ingestion.common import build_session
from power_forecast.modeling.backtest import monthly_folds, run_backtest
from power_forecast.modeling.metrics import score_by
from power_forecast.modeling.models import make_gbm, model_factories, select_features
from power_forecast.transform import quality, silver
from power_forecast.transform.features import FEATURES, TARGET, build_features

log = logging.getLogger(__name__)


def stage_ingest(settings: Settings, force: bool = False) -> None:
    session = build_session()
    eco2mix.ingest(settings, session, force=force)
    weather.ingest(settings, session, force=force)


def stage_transform(settings: Settings) -> None:
    raw_load = silver.read_eco2mix_bronze(
        sorted((settings.bronze_dir / "eco2mix").glob("eco2mix_*.csv"))
    )
    consumption = silver.build_consumption(raw_load, settings.quality.max_interpolated_gap_hours)

    raw_weather = silver.read_weather_bronze(
        sorted((settings.bronze_dir / "weather").glob("weather_*.json"))
    )
    national_weather = silver.build_national_weather(raw_weather, settings.weather_variables)

    results = quality.consumption_checks(consumption, settings.quality) + quality.weather_checks(
        national_weather, settings.quality
    )
    quality.enforce(results, settings.reports_dir / "quality_report.json")

    settings.silver_dir.mkdir(parents=True, exist_ok=True)
    consumption.to_parquet(settings.silver_dir / "consumption.parquet", index=False)
    national_weather.to_parquet(settings.silver_dir / "weather.parquet", index=False)
    log.info(
        "silver: consumption=%d rows, weather=%d rows", len(consumption), len(national_weather)
    )


def stage_features(settings: Settings) -> pd.DataFrame:
    consumption = pd.read_parquet(settings.silver_dir / "consumption.parquet")
    national_weather = pd.read_parquet(settings.silver_dir / "weather.parquet")
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(settings.warehouse_path)) as con:
        gold = build_features(con, consumption, national_weather, settings.timezone)
    settings.gold_dir.mkdir(parents=True, exist_ok=True)
    gold.to_parquet(settings.gold_dir / "features.parquet", index=False)
    return gold


def _load_gold(settings: Settings) -> pd.DataFrame:
    return pd.read_parquet(settings.gold_dir / "features.parquet")


def stage_backtest(settings: Settings) -> pd.DataFrame:
    gold = _load_gold(settings)
    folds = monthly_folds(
        pd.Timestamp(settings.test_start), gold["ts_utc"].max() + pd.Timedelta(hours=1)
    )
    preds = run_backtest(gold, model_factories(settings.random_state, settings.gbm_params), folds)

    # Same hours for every model (the RTE series has a few gaps).
    common = preds[preds["model"] == "rte_official"]["ts_utc"]
    preds = preds[preds["ts_utc"].isin(common)]

    out = settings.reports_dir
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(out / "backtest_predictions.parquet", index=False)

    overall = score_by(preds, ["model"])
    monthly = score_by(preds, ["fold", "model"])
    (out / "backtest_metrics.json").write_text(
        json.dumps(
            {"overall": overall.to_dict("records"), "monthly": monthly.to_dict("records")},
            indent=2,
        )
    )
    reporting.plot_mape_by_month(preds, figs / "mape_by_month.png")
    reporting.plot_error_by_hour(preds, figs / "mae_by_hour.png")
    winter_week = _first_monday_of(preds, month=1)
    reporting.plot_example_week(preds, figs / "example_week.png", winter_week)

    table = reporting.summary_markdown(overall)
    (out / "backtest_summary.md").write_text(
        f"# Walk-forward backtest ({folds[0].label} -> {folds[-1].label})\n\n{table}\n"
    )
    log.info("backtest results:\n%s", table)
    return overall


def _first_monday_of(preds: pd.DataFrame, month: int) -> str:
    ts = preds["ts_utc"]
    candidates = ts[(ts.dt.month == month) & (ts.dt.day_of_week == 0) & (ts.dt.hour == 0)]
    return str((candidates.min() if not candidates.empty else ts.min()).date())


def stage_train(settings: Settings) -> None:
    """Fit the final model on all history and save it with a model card."""
    gold = _load_gold(settings)

    # Permutation importance on the last 3 months, with a model fitted on the rest.
    cutoff = gold["ts_utc"].max() - pd.DateOffset(months=3)
    hist, recent = gold[gold["ts_utc"] < cutoff], gold[gold["ts_utc"] >= cutoff]
    probe = make_gbm(settings.random_state, **settings.gbm_params).fit(
        select_features(hist), hist[TARGET]
    )
    imp = permutation_importance(
        probe,
        select_features(recent),
        recent[TARGET],
        scoring="neg_mean_absolute_error",
        n_repeats=5,
        random_state=settings.random_state,
    )
    importance = pd.Series(imp.importances_mean, index=FEATURES)
    (settings.reports_dir / "figures").mkdir(parents=True, exist_ok=True)
    reporting.plot_importance(
        importance, settings.reports_dir / "figures" / "feature_importance.png"
    )

    model = make_gbm(settings.random_state, **settings.gbm_params).fit(
        select_features(gold), gold[TARGET]
    )
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, settings.models_dir / "gbm.joblib")

    metrics_path = settings.reports_dir / "backtest_metrics.json"
    card = {
        "model": "HistGradientBoostingRegressor",
        "target": TARGET,
        "horizon": "day-ahead (D+1, issued at noon D), hourly",
        "features": FEATURES,
        "hyperparameters": settings.gbm_params,
        "trained_on": {
            "from_utc": str(gold["ts_utc"].min()),
            "to_utc": str(gold["ts_utc"].max()),
            "rows": len(gold),
        },
        "backtest": json.loads(metrics_path.read_text())["overall"]
        if metrics_path.exists()
        else None,
        "permutation_importance_mae_mw": importance.sort_values(ascending=False).round(1).to_dict(),
        "versions": {
            "power_forecast": __version__,
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (settings.models_dir / "model_card.json").write_text(json.dumps(card, indent=2))
    log.info("model saved to %s", settings.models_dir / "gbm.joblib")
