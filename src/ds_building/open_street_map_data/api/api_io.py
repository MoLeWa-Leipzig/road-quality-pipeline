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

"""Input/output helpers for OpenStreetMap crawl data."""

import csv
import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

Point = tuple[float, float]  # Longitude, latitude


def read_locations(
    dir_path: str | Path,
    n_rows_per_file: int | None = None,
) -> set[Point]:
    """Read unique (lon, lat) pairs from CSVs, skipping incomplete coordinates."""
    directory = Path(dir_path)
    points: set[Point] = set()
    if not directory.is_dir():
        return points

    for path in directory.iterdir():
        if path.suffix.lower() != ".csv" or not path.is_file():
            continue
        frame = pd.read_csv(path, nrows=n_rows_per_file, usecols=lambda name: name in {"lon", "lat"})
        if not {"lon", "lat"}.issubset(frame.columns):
            continue
        coords = frame[["lon", "lat"]].dropna().drop_duplicates()
        points.update((float(lon), float(lat)) for lon, lat in coords.itertuples(index=False, name=None))
    return points


def read_new_locations(
    dir_path: str | Path,
    save_dir: str | Path,
    n_rows_per_file: int | None = None,
) -> set[Point]:
    """Exclude previously requested points, applying the row limit only to input files."""
    points = read_locations(dir_path, n_rows_per_file)
    new_points = points - read_locations(save_dir)
    log_msg("INFO", f"Found {len(new_points)} new locations among {len(points)} unique points.")
    return new_points


def save_raw_data(
    save_dir: str | Path,
    payload: dict[str, Any],
    batch: Sequence[Point],
    batch_idx: int,
    started_at: datetime,
) -> None:
    """Save the payload before marking this batch as requested for future runs."""
    payload_dir = Path(save_dir) / "payloads"
    payload_dir.mkdir(parents=True, exist_ok=True)
    stamp = started_at.isoformat()
    raw_path = payload_dir / f"{stamp}_overpass_batch_{batch_idx:05d}.json"
    raw_data = {"points": batch, "elements": payload["elements"]}
    with raw_path.open("w", encoding="utf-8") as output:
        json.dump(raw_data, output, indent=2, ensure_ascii=False)

    points_dir = Path(save_dir) / "requested_points"
    points_dir.mkdir(parents=True, exist_ok=True)
    points_path = points_dir / f"requested_points_at_{stamp}.csv"
    with points_path.open("a", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        if output.tell() == 0:
            writer.writerow(("lon", "lat"))
        writer.writerows(batch)


def log_msg(level: str, message: str) -> None:
    """Print a timestamped log line to stdout."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [{level}] {message}")
