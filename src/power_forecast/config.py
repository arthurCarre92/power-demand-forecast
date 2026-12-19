"""Typed, validated access to config/pipeline.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "pipeline.yaml"


@dataclass(frozen=True)
class City:
    name: str
    lat: float
    lon: float
    weight: float


@dataclass(frozen=True)
class QualityRules:
    min_hourly_completeness: float
    consumption_range_mw: tuple[float, float]
    temperature_range_c: tuple[float, float]
    max_interpolated_gap_hours: int


@dataclass(frozen=True)
class Settings:
    start: date
    end: date  # exclusive
    timezone: str
    data_dir: Path
    reports_dir: Path
    models_dir: Path
    eco2mix_url: str
    weather_url: str
    weather_variables: tuple[str, ...]
    cities: tuple[City, ...]
    quality: QualityRules
    test_start: date
    random_state: int
    gbm_params: dict[str, Any]

    @property
    def bronze_dir(self) -> Path:
        return self.data_dir / "bronze"

    @property
    def silver_dir(self) -> Path:
        return self.data_dir / "silver"

    @property
    def gold_dir(self) -> Path:
        return self.data_dir / "gold"

    @property
    def warehouse_path(self) -> Path:
        return self.data_dir / "warehouse.duckdb"


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_settings(path: Path | str = DEFAULT_CONFIG) -> Settings:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))

    start = date.fromisoformat(raw["period"]["start"])
    end = date.fromisoformat(raw["period"]["end"])
    test_start = date.fromisoformat(raw["model"]["test_start"])
    if not start < test_start < end:
        raise ValueError(f"Expected start < test_start < end, got {start}, {test_start}, {end}")

    cities = tuple(City(**c) for c in raw["sources"]["weather"]["cities"])
    if not cities or any(c.weight <= 0 for c in cities):
        raise ValueError("At least one city with a positive weight is required")

    q = raw["quality"]
    return Settings(
        start=start,
        end=end,
        timezone=raw["timezone"],
        data_dir=_resolve(raw["paths"]["data_dir"]),
        reports_dir=_resolve(raw["paths"]["reports_dir"]),
        models_dir=_resolve(raw["paths"]["models_dir"]),
        eco2mix_url=raw["sources"]["eco2mix"]["url"],
        weather_url=raw["sources"]["weather"]["url"],
        weather_variables=tuple(raw["sources"]["weather"]["variables"]),
        cities=cities,
        quality=QualityRules(
            min_hourly_completeness=float(q["min_hourly_completeness"]),
            consumption_range_mw=tuple(q["consumption_range_mw"]),
            temperature_range_c=tuple(q["temperature_range_c"]),
            max_interpolated_gap_hours=int(q["max_interpolated_gap_hours"]),
        ),
        test_start=test_start,
        random_state=int(raw["model"]["random_state"]),
        gbm_params=dict(raw["model"]["gbm"]),
    )
