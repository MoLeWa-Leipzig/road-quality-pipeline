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

"""Match sensor locations to nearby OSM ways and save their surface and smoothness tags."""

import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from pyproj import Transformer
from shapely.geometry import LineString, Point
from shapely.ops import transform

from src.ds_building.open_street_map_data.api.api_io import log_msg
from src.ds_building.open_street_map_data.api.parameter_settings import (
    CLOSEST_WAYS_MARGIN_M,
    HIGHWAY_ALLOWED_CAR_STREETS,
    MAX_POINT_DISTANCE_M,
)

# Project longitude and latitude into ETRS89 / UTM zone 33N for distances in metres.
_transformer = Transformer.from_crs("EPSG:4326", "EPSG:25833", always_xy=True)
Way = dict[str, Any]
Candidate = tuple[float, Way]
ProjectedWay = tuple[LineString, Way]
LABEL_COLUMNS = ["lon", "lat", "distance", "smoothness", "surface"]


def filter_relevant_streets(api_elements: list[Way]) -> list[Way]:
    """Keep ways with a highway classification suitable for car measurements."""
    return [
        way for way in api_elements
        if way.get("type") == "way"
        and (way.get("tags") or {}).get("highway") in HIGHWAY_ALLOWED_CAR_STREETS
    ]


def _project_ways(ways: list[Way]) -> list[ProjectedWay]:
    """Project each distinct way once per batch, retaining its first occurrence."""
    seen = set()
    projected = []
    for way in ways:
        if way.get("type") != "way" or way.get("id") in seen:
            continue
        seen.add(way.get("id"))
        geometry = way.get("geometry") or []
        if len(geometry) < 2:
            continue
        line = LineString([(node["lon"], node["lat"]) for node in geometry])
        projected.append((transform(_transformer.transform, line), way))
    return projected


def _closest_ways(point: dict, streets: list[ProjectedWay]) -> list[Candidate]:
    """Keep segments within the tie margin of the minimum distance in payload order."""
    if not streets:
        return []
    location = Point(_transformer.transform(point["lon"], point["lat"]))
    candidates = [(location.distance(line), way) for line, way in streets]
    minimum = min(distance for distance, _ in candidates)
    return [
        (distance, way) for distance, way in candidates
        if math.isclose(distance, minimum, abs_tol=CLOSEST_WAYS_MARGIN_M)
    ]


def find_closest_elements(
    point: dict, batch_payload: list[Way], batch_id: str
) -> list[Candidate] | None:
    """Match a single point against unprojected ways using the original batch interface."""
    return _closest_ways(point, _project_ways(batch_payload)) or None


def _unique_mode(values: list[str | None]) -> str | None:
    """Return the most frequent string, leaving missing or tied votes unresolved."""
    counts = Counter(value for value in values if isinstance(value, str))
    if not counts:
        return None

    most_votes = max(counts.values())
    winners = [value for value, votes in counts.items() if votes == most_votes]
    if len(winners) > 1:
        return None
    return winners[0]


def _append_tie(path: Path, entry: dict[str, Any]) -> None:
    """Append one decision to the existing audit CSV without rewriting earlier rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=entry.keys(), lineterminator="\n")
        if output.tell() == 0:
            writer.writeheader()
        writer.writerow(entry)


def create_location_label(
    point: dict, ways: list[Candidate] | None, batch_id: str, doc_path: str
) -> dict[str, Any] | None:
    """Resolve each tag independently and record the votes for ambiguous matches."""
    if not ways:
        return None

    # All near ties vote on tags, but the nearest way determines the distance.
    min_distance = min(distance for distance, _ in ways)
    if min_distance > MAX_POINT_DISTANCE_M:
        return None

    label = {"lat": point["lat"], "lon": point["lon"], "distance": min_distance}
    tags = [way.get("tags") or {} for _, way in ways]
    if len(tags) == 1:
        return {**label, "smoothness": tags[0].get("smoothness"), "surface": tags[0].get("surface")}

    audit = label.copy()
    for key in ("smoothness", "surface"):
        values = [tag.get(key) or None for tag in tags]
        label[key] = _unique_mode(values)
        audit[f"{key}_vals"] = values
        audit[key] = label[key]
    audit["source_file"] = batch_id
    _append_tie(Path(doc_path), audit)
    return label


def _match_batch(path: Path, duplicates_doc_file: str) -> list[dict[str, Any]]:
    """Reuse the projected roads for all requested coordinates in one payload."""
    with path.open(encoding="utf-8") as source:
        batch = json.load(source)
    streets = _project_ways(filter_relevant_streets(batch["elements"]))
    rows = []
    for lon, lat in batch["points"]:
        point = {"lat": lat, "lon": lon}
        ways = _closest_ways(point, streets)
        label = create_location_label(point, ways, path.name, duplicates_doc_file)
        if label is not None:
            rows.append(label)
    return rows


def process_crawled_data_to_nearest_location_label_df(
    payload_path: str,
    save_file: str,
    duplicates_doc_file: str,
    num_files: int | None = None,
) -> None:
    """Write one Parquet table, keeping the last match per location in sorted file order."""
    files = sorted(path for path in Path(payload_path).iterdir() if path.suffix == ".json")
    if num_files and num_files > 0:
        files = files[:num_files]

    rows = []
    for path in files:
        rows.extend(_match_batch(path, duplicates_doc_file))

    if not rows:
        log_msg("INFO", "No locations matched. No Parquet file written.")
        return

    labels = pd.DataFrame(rows, columns=LABEL_COLUMNS).drop_duplicates(
        subset=["lat", "lon"], keep="last"
    )
    Path(save_file).parent.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(save_file, index=False)
    log_msg("INFO", f"Saved {len(labels)} unique locations from {len(files)} payloads.")


def build_location_labels(
    payload_dir: str = "data/open_street_map/label_steps/raw_api_data/payloads",
    save_file: str = "data/open_street_map/label_steps/labeled_location_data/labeled_locations.parquet",
    duplicates_doc_file: str = "data/open_street_map/label_steps/labeled_location_data/duplicates.csv",
    num_files: int | None = None,
) -> None:
    """Build nearest-road OSM labels from saved Overpass payload JSON files."""
    process_crawled_data_to_nearest_location_label_df(
        payload_dir, save_file, duplicates_doc_file, num_files=num_files
    )


if __name__ == "__main__":
    build_location_labels()
