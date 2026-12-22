"""Client for the opendata.paris.fr (Opendatasoft Explore v2.1) API."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import requests

from paris_elev import config

log = logging.getLogger(__name__)


def _get(url: str, *, params: dict[str, Any] | None = None, stream: bool = False) -> requests.Response:
    """GET with simple retry/backoff on network errors and 5xx/429."""
    last_exc: Exception | None = None
    for attempt in range(1, config.HTTP_RETRIES + 1):
        try:
            resp = requests.get(url, params=params, stream=stream, timeout=config.HTTP_TIMEOUT_S)
            if resp.status_code == 429 or resp.status_code >= 500:
                raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
            resp.raise_for_status()
            return resp
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status is not None and status < 500 and status != 429:
                raise  # client error: retrying will not help
            last_exc = exc
            wait = 2 ** attempt
            log.warning("Request failed (%s), attempt %d/%d, retrying in %ds",
                        exc, attempt, config.HTTP_RETRIES, wait)
            time.sleep(wait)
    raise RuntimeError(f"GET {url} failed after {config.HTTP_RETRIES} attempts") from last_exc


def dataset_url(dataset_id: str = config.DATASET_ID) -> str:
    return f"{config.API_BASE_URL}/catalog/datasets/{dataset_id}"


def fetch_metadata(dataset_id: str = config.DATASET_ID) -> dict[str, Any]:
    """Return the dataset's catalog metadata (fields, last modification, ...)."""
    return _get(dataset_url(dataset_id)).json()


def download_csv(
    dest: Path,
    dataset_id: str = config.DATASET_ID,
    *,
    delimiter: str = ";",
    where: str | None = None,
) -> int:
    """Stream the full CSV export of a dataset to `dest`. Returns bytes written.

    The export endpoint returns all records (no 100-row pagination limit).
    """
    params: dict[str, Any] = {"delimiter": delimiter}
    if where:
        params["where"] = where
    url = f"{dataset_url(dataset_id)}/exports/csv"

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    written = 0
    with _get(url, params=params, stream=True) as resp, tmp.open("wb") as fh:
        for chunk in resp.iter_content(chunk_size=1 << 16):
            fh.write(chunk)
            written += len(chunk)
    tmp.replace(dest)  # atomic: no half-written CSV left behind on failure
    return written
