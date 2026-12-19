# Walk-forward backtest (2025-11 -> 2026-10)

| Model | MAE (MW) | RMSE (MW) | MAPE (%) | Bias (MW) | Hours |
|---|---:|---:|---:|---:|---:|
| Gradient boosting | 1,080 | 1,449 | 2.05 | -589 | 8,758 |
| RTE official D-1 forecast | 1,474 | 1,847 | 2.90 | -1,136 | 8,758 |
| Ridge regression | 1,752 | 2,237 | 3.51 | -825 | 8,758 |
| Seasonal naive (D-7) | 3,499 | 5,107 | 6.52 | -6 | 8,758 |
