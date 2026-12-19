"""Data-quality checks on the silver tables.

A failed ``error`` check stops the pipeline; a failed ``warning`` check is only logged and
written to the quality report.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

from power_forecast.config import QualityRules

log = logging.getLogger(__name__)

Severity = Literal["error", "warning"]


class DataQualityError(RuntimeError):
    pass


@dataclass(frozen=True)
class CheckResult:
    dataset: str
    check: str
    passed: bool
    severity: Severity
    details: str


def check_unique_timestamps(df: pd.DataFrame, dataset: str) -> CheckResult:
    n = int(df["ts_utc"].duplicated().sum())
    return CheckResult(dataset, "unique_timestamps", n == 0, "error", f"{n} duplicates")


def check_regular_hourly_index(df: pd.DataFrame, dataset: str) -> CheckResult:
    steps = df["ts_utc"].sort_values().diff().dropna()
    irregular = int((steps != pd.Timedelta(hours=1)).sum())
    return CheckResult(
        dataset, "regular_hourly_index", irregular == 0, "error", f"{irregular} irregular steps"
    )


def check_completeness(df: pd.DataFrame, col: str, dataset: str, minimum: float) -> CheckResult:
    ratio = float(df[col].notna().mean()) if len(df) else 0.0
    return CheckResult(
        dataset,
        f"completeness:{col}",
        ratio >= minimum,
        "error",
        f"{ratio:.4%} non-null (min {minimum:.2%})",
    )


def check_range(
    df: pd.DataFrame, col: str, dataset: str, low: float, high: float, severity: Severity = "error"
) -> CheckResult:
    values = df[col].dropna()
    bad = int(((values < low) | (values > high)).sum())
    return CheckResult(
        dataset, f"range:{col}", bad == 0, severity, f"{bad} values outside [{low}, {high}]"
    )


def check_imputed_share(df: pd.DataFrame, dataset: str, maximum: float = 0.01) -> CheckResult:
    share = float(df["is_imputed"].mean()) if "is_imputed" in df else 0.0
    return CheckResult(
        dataset, "imputed_share", share <= maximum, "warning", f"{share:.3%} imputed rows"
    )


def consumption_checks(df: pd.DataFrame, rules: QualityRules) -> list[CheckResult]:
    name = "silver.consumption"
    low, high = rules.consumption_range_mw
    return [
        check_unique_timestamps(df, name),
        check_regular_hourly_index(df, name),
        check_completeness(df, "consumption_mw", name, rules.min_hourly_completeness),
        check_range(df, "consumption_mw", name, low, high),
        check_imputed_share(df, name),
        # benchmark only, not used for training
        check_range(df, "rte_forecast_d1_mw", name, low, high, severity="warning"),
    ]


def weather_checks(df: pd.DataFrame, rules: QualityRules) -> list[CheckResult]:
    name = "silver.weather"
    low, high = rules.temperature_range_c
    return [
        check_unique_timestamps(df, name),
        check_regular_hourly_index(df, name),
        check_completeness(df, "temperature_2m", name, rules.min_hourly_completeness),
        check_range(df, "temperature_2m", name, low, high),
        check_range(df, "cloud_cover", name, 0, 100, severity="warning"),
    ]


def enforce(results: list[CheckResult], report_path: Path | None = None) -> None:
    """Log every result, persist the report, and raise if any blocking check failed."""
    for r in results:
        level = (
            logging.INFO
            if r.passed
            else (logging.ERROR if r.severity == "error" else logging.WARNING)
        )
        log.log(
            level, "[%s] %s %s: %s", "PASS" if r.passed else "FAIL", r.dataset, r.check, r.details
        )
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps([asdict(r) for r in results], indent=2))
    blocking = [r for r in results if not r.passed and r.severity == "error"]
    if blocking:
        raise DataQualityError(
            "Blocking data-quality failures: "
            + "; ".join(f"{r.dataset} {r.check}" for r in blocking)
        )
