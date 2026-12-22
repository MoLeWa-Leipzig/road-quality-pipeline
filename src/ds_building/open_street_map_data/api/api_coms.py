# Copyright 2026 Universität Leipzig
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Overpass API request helpers for fetching OpenStreetMap way tags."""

import os
import random
import time
from collections.abc import Sequence
from typing import Any

import requests

from src.ds_building.open_street_map_data.api.api_io import Point, log_msg
from src.ds_building.open_street_map_data.api.parameter_settings import (
    OVERPASS_URLS,
    OVERPASS_USER_AGENT,
)

RETRYABLE_STATUSES = {408, 429, 500, 502, 503, 504}


def _overpass_headers() -> dict[str, str]:
    """Return HTTP headers accepted by public Overpass instances."""
    return {
        "Accept": "application/json",
        "Accept-Language": "en",
        "User-Agent": os.getenv("OSM_OVERPASS_USER_AGENT", OVERPASS_USER_AGENT),
    }


def _build_query(
    points: Sequence[Point], radius_m: int, timeout_s: int, include_surface_features: bool
) -> str:
    """Convert (lon, lat) input to Overpass (lat, lon) radius queries."""
    tags = ("highway", "surface", "smoothness") if include_surface_features else ("highway",)
    ways = [
        f'  way(around:{radius_m},{lat},{lon})["{tag}"];'
        for lon, lat in points
        for tag in tags
    ]
    header = f"[out:json][timeout:{int(timeout_s)}];"
    return "\n".join([header, "(", *ways, ");", "out tags geom;"])


def _overpass(query: str, timeout_s: int = 90, url: str = "") -> dict[str, Any]:
    """Send one query and reject incomplete results before recording any points."""
    if not query.strip():
        raise ValueError("Overpass query is empty.")

    response = requests.post(
        url or OVERPASS_URLS[0],
        data={"data": query.strip()},
        timeout=timeout_s,
        headers=_overpass_headers(),
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("elements"), list):
        raise ValueError("Overpass response has no elements list.")
    # Overpass can report a runtime error alongside partial results with HTTP 200.
    if payload.get("remark"):
        raise ValueError("Overpass reported a problem with the query.")
    return payload


def _overpass_with_retries(
    query: str,
    timeout_s: int = 90,
    max_tries_per_server: int = 5,
    base_backoff_s: float = 1.0,
    max_backoff_s: float = 20.0,
) -> dict[str, Any]:
    """Retry timeouts and transient HTTP failures before switching servers."""
    for server_idx, url in enumerate(OVERPASS_URLS, start=1):
        log_msg("INFO", f"Overpass server {server_idx}/{len(OVERPASS_URLS)}: {url}")
        for attempt in range(1, max_tries_per_server + 1):
            try:
                return _overpass(query, timeout_s=timeout_s, url=url)
            except (requests.Timeout, requests.HTTPError) as error:
                if isinstance(error, requests.HTTPError) and (
                    error.response is None or error.response.status_code not in RETRYABLE_STATUSES
                ):
                    raise
                if attempt == max_tries_per_server and server_idx == len(OVERPASS_URLS):
                    raise

                backoff = min(max_backoff_s, base_backoff_s * 2 ** (attempt - 1))
                delay = backoff + random.uniform(0.0, 0.5)
                reason = "timeout" if error.response is None else f"HTTP {error.response.status_code}"
                log_msg("WARN", f"Attempt {attempt} failed ({reason}). Retrying in {delay:.1f}s.")
                time.sleep(delay)

    raise RuntimeError("No Overpass request attempts configured.")


def request_api_labels_multi(
    points: Sequence[Point],
    radius_m: int = 20,
    timeout_s: int = 90,
    include_surface_features: bool = False,
) -> dict[str, Any]:
    """Fetch nearby ways for a batch, including geometry and all available tags.

    By default, select ways tagged with highway. Optionally also select ways
    tagged with surface or smoothness even when they have no highway tag.
    """
    if not points:
        return {"elements": []}

    query = _build_query(points, radius_m, timeout_s, include_surface_features)
    return _overpass_with_retries(query, timeout_s=timeout_s)
