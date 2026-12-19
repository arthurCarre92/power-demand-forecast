"""Extract RTE eCO2mix national consumption (ODRÉ open-data platform)."""

from __future__ import annotations

import logging
from pathlib import Path

import requests

from power_forecast.config import Settings
from power_forecast.ingestion.common import Chunk, get_with_retry, period_chunks, write_bronze

log = logging.getLogger(__name__)

COLUMNS = ("date_heure", "consommation", "prevision_j1")


def build_params(chunk: Chunk) -> dict[str, str]:
    """Filter rows and columns on the server side."""
    return {
        "select": ",".join(COLUMNS),
        "where": (
            f'date_heure >= "{chunk.start.isoformat()}" and date_heure < "{chunk.end.isoformat()}"'
        ),
        "order_by": "date_heure",
        "delimiter": ",",
    }


def ingest(settings: Settings, session: requests.Session, force: bool = False) -> list[Path]:
    """Download one CSV per year into bronze. Idempotent: existing years are skipped."""
    out_dir = settings.bronze_dir / "eco2mix"
    written = []
    for chunk in period_chunks(settings.start, settings.end, months=12):
        path = out_dir / f"eco2mix_{chunk.label}.csv"
        if path.exists() and not force:
            log.info("eco2mix: %s already in bronze, skipping", path.name)
            continue
        params = build_params(chunk)
        resp = get_with_retry(session, settings.eco2mix_url, params=params, timeout=120)
        if not resp.content.strip():
            raise RuntimeError(f"eco2mix returned an empty extract for {chunk}")
        write_bronze(path, resp.content, settings.eco2mix_url, params)
        written.append(path)
    return written
