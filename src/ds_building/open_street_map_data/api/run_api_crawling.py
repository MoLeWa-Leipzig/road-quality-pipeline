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

"""Fetch raw OpenStreetMap ways for previously unrequested sensor locations."""

import random
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

from src.ds_building.open_street_map_data.api.api_coms import request_api_labels_multi
from src.ds_building.open_street_map_data.api.api_io import (
    Point,
    log_msg,
    read_new_locations,
    save_raw_data,
)


def make_batches(seq: list[Point], size: int) -> Iterator[list[Point]]:
    """Yield consecutive batches without copying the entire point list upfront."""
    for start in range(0, len(seq), size):
        yield seq[start : start + size]


def _time_limit_reached(start: float, max_minutes: float | None) -> bool:
    """Check the crawl budget between requests, including time spent retrying."""
    if max_minutes is None or time.monotonic() - start < max_minutes * 60:
        return False
    log_msg("WARN", f"Stopping crawl after reaching the {max_minutes} minute limit.")
    return True


def crawl_api_data_points(
    points: set[Point],
    save_dir: str | None = None,
    radius_m: int = 25,
    batch_size: int = 250,
    timeout_s: int = 90,
    include_surface_features: bool = False,
    save_raw_json: bool = False,
    max_consecutive_failures: int = 10,
    max_minutes: float | None = None,
) -> pd.DataFrame:
    """Request sorted (lon, lat) batches and optionally persist successful responses.

    Failed batches remain eligible for the next run. Stop on consecutive failures
    or when the time budget expires between batches. Return an empty DataFrame
    for compatibility. The next pipeline stage derives labels from saved JSON.
    """
    started_at = datetime.now()
    start = time.monotonic()
    consecutive_failures = 0
    batches = make_batches(sorted(points), batch_size)
    for batch_idx, batch in enumerate(batches, start=1):
        if _time_limit_reached(start, max_minutes):
            break

        log_msg("INFO", f"Batch {batch_idx}: querying {len(batch)} points")
        try:
            payload = request_api_labels_multi(
                batch,
                radius_m=radius_m,
                timeout_s=timeout_s,
                include_surface_features=include_surface_features,
            )
        except (requests.RequestException, ValueError) as error:
            consecutive_failures += 1
            reason = type(error).__name__
            if isinstance(error, requests.HTTPError) and error.response is not None:
                reason = f"HTTP {error.response.status_code}"
            log_msg("ERROR", f"Batch {batch_idx} failed ({reason}).")
            if consecutive_failures >= max_consecutive_failures:
                log_msg("ERROR", f"Stopping crawl after {consecutive_failures} consecutive failures.")
                break
            continue

        consecutive_failures = 0
        if save_dir is not None and save_raw_json:
            save_raw_data(save_dir, payload, batch, batch_idx, started_at)
            log_msg("INFO", f"Batch {batch_idx}: saved payload and requested points.")

        if _time_limit_reached(start, max_minutes):
            break
        time.sleep(random.uniform(0.5, 1.5))

    return pd.DataFrame()


def crawl_api_data(
    dir_path: str,
    save_dir: str,
    api_radius_m: int = 25,
    max_distance_m: float = 2,
    batch_size: int = 5,
    timeout_s: int = 90,
    nrows_per_file: int | None = None,
    round_to: int = 6,
    include_surface_features: bool = False,
    save_raw_json: bool = False,
    max_consecutive_failures: int = 10,
    max_minutes: float | None = None,
) -> pd.DataFrame:
    """Crawl new coordinates, returning an empty DataFrame as in crawl_api_data_points.

    Coordinates are compared without rounding. The legacy round_to and
    max_distance_m parameters do not affect API requests or deduplication.
    """
    new_points = read_new_locations(
        dir_path,
        Path(save_dir) / "requested_points",
        n_rows_per_file=nrows_per_file,
    )
    return crawl_api_data_points(
        new_points,
        save_dir=save_dir,
        radius_m=api_radius_m,
        batch_size=batch_size,
        timeout_s=timeout_s,
        include_surface_features=include_surface_features,
        save_raw_json=save_raw_json,
        max_consecutive_failures=max_consecutive_failures,
        max_minutes=max_minutes,
    )


if __name__ == "__main__":
    crawl_api_data(
        "data/molewa/raw",
        "data/open_street_map/label_steps/raw_api_data",
        api_radius_m=10,
        batch_size=50,
        save_raw_json=True,
    )
