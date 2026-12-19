"""Extra analyses on the pipeline outputs (thermosensitivity, RTE bias, monthly errors)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from power_forecast.config import load_settings


def main() -> None:
    s = load_settings()
    gold = pd.read_parquet(s.gold_dir / "features.parquet")
    preds = pd.read_parquet(s.reports_dir / "backtest_predictions.parquet")
    silver = pd.read_parquet(s.silver_dir / "consumption.parquet")

    # 1. Temperature sensitivity: daily mean load vs daily mean temperature, cold working days.
    daily = (
        gold.assign(day=gold["ts_utc"].dt.date)
        .groupby("day")
        .agg(
            load=("consumption_mw", "mean"),
            temp=("temp_mean_24h", "mean"),
            off=("is_weekend", "max"),
            holiday=("is_holiday", "max"),
        )
    )
    cold = daily[(daily["off"] == 0) & (daily["holiday"] == 0) & (daily["temp"] < 12)]
    slope = np.polyfit(cold["temp"], cold["load"], 1)[0]
    print(f"Thermosensitivity (working days < 12 °C): {slope:,.0f} MW per °C\n")

    # 2. RTE D-1 forecast bias against the definitive series, per year.
    err = silver["rte_forecast_d1_mw"] - silver["consumption_mw"]
    by_year = pd.DataFrame(
        {
            "bias_mw": err.groupby(silver["ts_utc"].dt.year).mean(),
            "mape_pct": (err.abs() / silver["consumption_mw"])
            .groupby(silver["ts_utc"].dt.year)
            .mean()
            * 100,
        }
    ).round(2)
    print("RTE D-1 forecast vs definitive load, by year:\n", by_year, "\n")

    # 3. Backtest MAPE with and without each model's mean bias.
    rows = []
    for model, g in preds.groupby("model"):
        e = g["y_pred"] - g["y_true"]
        rows.append(
            {
                "model": model,
                "mape_pct": (e.abs() / g["y_true"]).mean() * 100,
                "debiased_mape_pct": ((e - e.mean()).abs() / g["y_true"]).mean() * 100,
                "bias_mw": e.mean(),
            }
        )
    print(pd.DataFrame(rows).set_index("model").round(2), "\n")

    # 4. Monthly MAPE.
    preds["month"] = preds["ts_utc"].dt.to_period("M")
    ape = (preds["y_pred"] - preds["y_true"]).abs() / preds["y_true"] * 100
    print(
        "Monthly MAPE (%):\n",
        preds.assign(ape=ape).pivot_table(index="month", columns="model", values="ape").round(2),
    )


if __name__ == "__main__":
    main()
