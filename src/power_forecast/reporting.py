"""Figures and markdown summary for the backtest."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from power_forecast.modeling.metrics import score_by  # noqa: E402

COLORS = {
    "seasonal_naive": "#9aa0a6",
    "ridge": "#f2a541",
    "gbm": "#1f6feb",
    "rte_official": "#d1495b",
}
LABELS = {
    "seasonal_naive": "Seasonal naive (D-7)",
    "ridge": "Ridge regression",
    "gbm": "Gradient boosting",
    "rte_official": "RTE official D-1 forecast",
}


def _style(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def plot_mape_by_month(preds: pd.DataFrame, path: Path) -> None:
    by = score_by(preds, ["fold", "model"])
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for model, g in by.groupby("model"):
        ax.plot(g["fold"], g["mape_pct"], marker="o", color=COLORS[model], label=LABELS[model])
    _style(ax, "Monthly MAPE, walk-forward backtest", "MAPE (%)")
    ax.legend(frameon=False)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_example_week(preds: pd.DataFrame, path: Path, start: str) -> None:
    week = preds[
        (preds["ts_utc"] >= start) & (preds["ts_utc"] < pd.Timestamp(start) + pd.Timedelta(days=7))
    ]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    actual = week[week["model"] == "gbm"]
    ax.plot(actual["ts_utc"], actual["y_true"] / 1000, color="black", lw=2, label="Actual load")
    for model in ("gbm", "rte_official"):
        g = week[week["model"] == model]
        ax.plot(
            g["ts_utc"],
            g["y_pred"] / 1000,
            color=COLORS[model],
            lw=1.4,
            ls="--",
            label=LABELS[model],
        )
    _style(ax, f"Week of {start}: forecast vs actual", "National load (GW)")
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_error_by_hour(preds: pd.DataFrame, path: Path) -> None:
    by = score_by(preds, ["hour_local", "model"])
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for model, g in by.groupby("model"):
        ax.plot(g["hour_local"], g["mae_mw"], marker=".", color=COLORS[model], label=LABELS[model])
    _style(ax, "Mean absolute error by local hour", "MAE (MW)")
    ax.set_xlabel("Hour of day (Europe/Paris)")
    ax.set_xticks(range(0, 24, 2))
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_importance(importance: pd.Series, path: Path) -> None:
    imp = importance.sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(imp.index, imp.values, color=COLORS["gbm"])
    _style(ax, "Permutation importance (MAE increase, MW)", "")
    ax.grid(axis="x", alpha=0.3)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def summary_markdown(overall: pd.DataFrame) -> str:
    lines = [
        "| Model | MAE (MW) | RMSE (MW) | MAPE (%) | Bias (MW) | Hours |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in overall.sort_values("mape_pct").iterrows():
        lines.append(
            f"| {LABELS.get(r['model'], r['model'])} | {r['mae_mw']:,.0f} | {r['rmse_mw']:,.0f} "
            f"| {r['mape_pct']:.2f} | {r['bias_mw']:+,.0f} | {int(r['n']):,} |"
        )
    return "\n".join(lines)
