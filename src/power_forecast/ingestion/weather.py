"""Extract hourly historical weather *forecasts* from Open-Meteo for several French cities."""

from __future__ import annotations

import json
import logging
from datetime import timedelta
from pathlib import Path

import requests

from power_forecast.config import Settings
from power_forecast.ingestion.common import Chunk, get_with_retry, period_chunks, write_bronze

log = logging.getLogger(__name__)

# yearly requests for all cities time out on the API side
CHUNK_MONTHS = 3


def build_params(settings: Settings, chunk: Chunk) -> dict[str, str]:
    """One multi-location request for all cities over the chunk."""
    return {
        "latitude": ",".join(str(c.lat) for c in settings.cities),
        "longitude": ",".join(str(c.lon) for c in settings.cities),
        "hourly": ",".join(settings.weather_variables),
        "start_date": chunk.start.isoformat(),
        "end_date": (chunk.end - timedelta(days=1)).isoformat(),  # API end date is inclusive
        "timezone": "GMT",
    }


def ingest(settings: Settings, session: requests.Session, force: bool = False) -> list[Path]:
    out_dir = settings.bronze_dir / "weather"
    written = []
    for chunk in period_chunks(settings.start, settings.end, months=CHUNK_MONTHS):
        path = out_dir / f"weather_{chunk.label}.json"
        if path.exists() and not force:
            log.info("weather: %s already in bronze, skipping", path.name)
            continue
        params = build_params(settings, chunk)
        resp = get_with_retry(session, settings.weather_url, params=params, timeout=90)
        body = resp.json()
        locations = body if isinstance(body, list) else [body]
        if len(locations) != len(settings.cities):
            raise RuntimeError(
                f"weather: expected {len(settings.cities)} locations, got {len(locations)}"
            )
        # keep the city name with each location instead of relying on order
        enriched = [
            {"city": city.name, "weight": city.weight, **loc}
            for city, loc in zip(settings.cities, locations, strict=True)
        ]
        write_bronze(path, json.dumps(enriched).encode(), settings.weather_url, params)
        written.append(path)
    return written
