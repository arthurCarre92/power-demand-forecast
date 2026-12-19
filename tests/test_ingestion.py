from datetime import date

import pytest
import requests

from power_forecast.ingestion.common import Chunk, get_with_retry, period_chunks
from power_forecast.ingestion.eco2mix import build_params


def test_yearly_chunks_cover_period_without_overlap():
    chunks = period_chunks(date(2022, 3, 15), date(2024, 2, 1), months=12)
    assert chunks == [
        Chunk(date(2022, 3, 15), date(2023, 1, 1)),
        Chunk(date(2023, 1, 1), date(2024, 1, 1)),
        Chunk(date(2024, 1, 1), date(2024, 2, 1)),
    ]


def test_quarterly_chunks_are_calendar_aligned():
    chunks = period_chunks(date(2022, 2, 10), date(2022, 10, 1), months=3)
    assert [(c.start, c.end) for c in chunks] == [
        (date(2022, 2, 10), date(2022, 4, 1)),
        (date(2022, 4, 1), date(2022, 7, 1)),
        (date(2022, 7, 1), date(2022, 10, 1)),
    ]


def test_quarter_chunk_crosses_year_boundary():
    chunks = period_chunks(date(2022, 11, 5), date(2023, 2, 1), months=3)
    assert [c.end for c in chunks] == [date(2023, 1, 1), date(2023, 2, 1)]


@pytest.mark.parametrize("months", [5, 7, 0])
def test_chunk_size_must_divide_a_year(months):
    with pytest.raises(ValueError):
        period_chunks(date(2022, 1, 1), date(2023, 1, 1), months=months)


def test_eco2mix_params_filter_server_side():
    params = build_params(Chunk(date(2024, 1, 1), date(2025, 1, 1)))
    assert params["select"] == "date_heure,consommation,prevision_j1"
    assert '"2024-01-01"' in params["where"] and '"2025-01-01"' in params["where"]


class _FlakySession:
    """Fails with a broken connection N times, then succeeds."""

    def __init__(self, failures: int):
        self.failures, self.calls = failures, 0

    def get(self, url, params, timeout):
        self.calls += 1
        if self.calls <= self.failures:
            raise requests.exceptions.ChunkedEncodingError("connection broken")
        resp = requests.Response()
        resp.status_code, resp._content = 200, b"ok"
        return resp


def test_get_with_retry_recovers_from_broken_connections():
    session = _FlakySession(failures=2)
    resp = get_with_retry(session, "https://x", {}, timeout=1, attempts=3, base_delay=0)
    assert resp.content == b"ok" and session.calls == 3


def test_get_with_retry_gives_up_eventually():
    session = _FlakySession(failures=5)
    with pytest.raises(requests.exceptions.ChunkedEncodingError):
        get_with_retry(session, "https://x", {}, timeout=1, attempts=3, base_delay=0)
