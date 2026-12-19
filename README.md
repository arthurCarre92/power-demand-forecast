# Day-ahead forecasting of French electricity demand

Forecast of the hourly national electricity consumption in France for the next day (D+1),
built on public data and compared with the day-ahead forecast published by RTE.

| Backtest Nov 2025 - Oct 2026 (8,758 hours) | MAE (MW) | MAPE (%) |
|---|---:|---:|
| Seasonal naive (same hour last week) | 3,499 | 6.52 |
| Ridge regression | 1,752 | 3.51 |
| Gradient boosting | 1,080 | 2.05 |
| RTE D-1 forecast | 1,474 | 2.90 |

See [Limitations](#limitations) for the comparison with RTE.

## Context

Electricity has to be produced at the moment it is consumed, so the next day's production
plan relies on a demand forecast, and forecast errors are covered by reserves. In France,
demand depends strongly on temperature because of electric heating: about 2.1 GW per °C on
winter working days in this dataset (`scripts/diagnostics.py`).

**Problem.** At noon on day D, forecast the 24 hourly values of D+1 using only the data
available at that time.

## Pipeline

```
ingest              transform               features            backtest / train
ODRÉ (RTE)  ──► bronze/eco2mix/*.csv ──► silver/*.parquet ──► gold table  ──► reports/
Open-Meteo  ──► bronze/weather/*.json     + quality checks     (DuckDB)        models/
```

* **Bronze**: raw files as downloaded, one file per period, with a `_manifest.json`
  (URL, parameters, date, SHA-256). Files already present are skipped on a re-run.
  Network errors are retried with exponential backoff.
* **Silver**: hourly series in UTC, duplicates removed, gaps of 3 h or less interpolated and
  flagged. Quality checks (unique timestamps, regular index, completeness, value ranges)
  stop the pipeline on failure and write `reports/quality_report.json`.
* **Gold**: feature table built with SQL in DuckDB (window functions and lag self-joins),
  stored in `data/warehouse.duckdb` and as Parquet.
* **Models**: seasonal naive, ridge and gradient boosting, evaluated with a monthly
  walk-forward backtest. The final model is saved with a model card.

## Design choices

| Choice | Reason |
|---|---|
| Load lags of 48 h or more (`lag_48h`, `lag_168h`, 24 h mean ending 48 h before) | At noon on D the last known load is around D 11:00. A shorter lag would use data not yet available. |
| Weather from archived forecasts | In production only forecasts are available. |
| Temperature weighted by population over 10 metro areas | Demand is concentrated where people live. |
| Timestamps stored in UTC, calendar features in local time | Avoids the duplicated and missing hours of daylight saving time. |
| Walk-forward backtest, monthly refit | A random split would put future data in the training set. |
| Seasonal naive and RTE as references | A simple baseline and the operator's own forecast. |
| HistGradientBoosting | Non-linear temperature effect and interactions with the hour of the day. |
| Parameters in YAML, one CLI command per stage | Each stage can be run or scheduled on its own. |

## Results

![Monthly MAPE](reports/figures/mape_by_month.png)
![Example winter week](reports/figures/example_week.png)

* Gradient boosting divides the error of the naive baseline by 3.2 and is 40 % better than
  ridge regression.
* Most important features (permutation importance): load one week before, hour, day of
  week, load 48 h before, 24 h mean temperature.

## Limitations

1. The target is RTE's definitive consumption, revised several months later. RTE's D-1
   forecast has a mean bias of about -1.1 GW against this series since 2023. After removing
   each forecast's mean bias, MAPE is 1.96 % for the model and 2.27 % for RTE.
2. Open-Meteo historical forecasts are built from the first hours of successive model runs,
   so they are closer to a short-range forecast than to a real 24-36 h forecast.
3. RTE is better in winter (January 2026: 2.07 % vs 2.86 %). Tree models do not extrapolate
   beyond the temperatures seen in training, and the cold week of 5 January 2026 is
   under-forecast.

## Data issues found

* The source contains duplicated UTC timestamps on each spring DST night (20 rows,
  2022-2026). They are removed in silver.
* Definitive data is half-hourly and recent data quarter-hourly; both are averaged to hourly.
* Yearly weather requests timed out, so they were split by quarter, and a retry was added
  for connections dropped during the download.

## Usage

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python -m power_forecast all          # ingest, transform, features, backtest, train
python -m power_forecast backtest     # a single stage

pytest
ruff check src tests scripts
```

Docker: `make docker`. About 3 minutes once the data is downloaded.

```
config/pipeline.yaml        parameters (period, sources, cities, quality rules, model)
src/power_forecast/
  ingestion/                API clients, chunking, retries, manifest
  transform/silver.py       cleaning, resampling, gaps, national weather
  transform/quality.py      quality checks
  transform/features.py     feature table (DuckDB) and calendar
  modeling/                 models, backtest, metrics
  pipeline.py, cli.py       stages and command line
tests/                      unit tests on synthetic data
reports/                    metrics, quality report, figures
models/model_card.json      final model description
```

## Next steps

1. Probabilistic forecasts (quantiles).
2. Better winter extrapolation, for example a linear temperature term combined with
   gradient boosting on the residual.
3. Store daily weather forecast snapshots to get true D-1 weather.
4. Scheduling, experiment tracking, drift monitoring and an API for the forecast.

## Data sources

* RTE eCO2mix national data, via [ODRÉ](https://odre.opendatasoft.com/), Licence Ouverte / Etalab 2.0.
* [Open-Meteo](https://open-meteo.com/) Historical Forecast API, CC BY 4.0.
