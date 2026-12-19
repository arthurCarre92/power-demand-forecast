"""Shared ingestion utilities: resilient HTTP session, chunking, bronze writes + lineage."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

log = logging.getLogger(__name__)


def build_session(retries: int = 5, backoff_factor: float = 1.5) -> requests.Session:
    """HTTP session with exponential backoff on transient errors (429 / 5xx)."""
    retry = Retry(
        total=retries,
        backoff_factor=backoff_factor,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        respect_retry_after_header=True,
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers["User-Agent"] = "power-forecast/0.1 (data pipeline)"
    return session


TRANSIENT_ERRORS = (
    requests.exceptions.ConnectionError,  # includes read timeouts on the body
    requests.exceptions.ChunkedEncodingError,  # connection dropped mid-response
    requests.exceptions.Timeout,
)


def get_with_retry(
    session: requests.Session,
    url: str,
    params: dict,
    timeout: float,
    attempts: int = 4,
    base_delay: float = 5.0,
) -> requests.Response:
    """GET with retries on network errors, including a connection dropped during the body.

    urllib3 ``Retry`` does not cover errors raised while the body is being read.
    """
    for attempt in range(1, attempts + 1):
        try:
            resp = session.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            _ = resp.content  # read the body inside the try
            return resp
        except TRANSIENT_ERRORS as exc:
            if attempt == attempts:
                raise
            delay = base_delay * 2 ** (attempt - 1)
            log.warning(
                "transient error (%s), retry %d/%d in %.0fs",
                type(exc).__name__,
                attempt,
                attempts - 1,
                delay,
            )
            time.sleep(delay)
    raise AssertionError("unreachable")


@dataclass(frozen=True)
class Chunk:
    """Half-open date interval [start, end)."""

    start: date
    end: date

    @property
    def label(self) -> str:
        return f"{self.start:%Y%m%d}_{self.end:%Y%m%d}"


def _next_boundary(d: date, months: int) -> date:
    """First day of the next ``months``-aligned period (12 -> next 1 Jan, 3 -> next quarter)."""
    index = (d.month - 1) // months * months + months  # 0-based month index of the next boundary
    return date(d.year + index // 12, index % 12 + 1, 1)


def period_chunks(start: date, end: date, months: int = 12) -> list[Chunk]:
    """Split [start, end) into calendar-aligned chunks (stable file names across runs)."""
    if start >= end:
        raise ValueError("start must be before end")
    if months not in (1, 2, 3, 4, 6, 12):
        raise ValueError("months must divide 12")
    chunks, cursor = [], start
    while cursor < end:
        nxt = min(_next_boundary(cursor, months), end)
        chunks.append(Chunk(cursor, nxt))
        cursor = nxt
    return chunks


def write_bronze(path: Path, payload: bytes, source_url: str, params: dict) -> None:
    """Write a raw extract atomically and record lineage in a manifest next to it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(payload)
    tmp.replace(path)

    manifest_path = path.parent / "_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest[path.name] = {
        "source_url": source_url,
        "params": params,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    log.info("bronze: wrote %s (%.1f kB)", path.name, len(payload) / 1024)
