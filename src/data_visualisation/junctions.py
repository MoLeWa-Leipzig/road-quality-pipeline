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

"""Street junctions from the Overpass payloads saved by the OSM pipeline."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np

from src.data_visualisation.config import JUNCTION_HIGHWAYS


def load_junctions(payload_dir: Path, highways: tuple[str, ...] = JUNCTION_HIGHWAYS) -> np.ndarray:
    """(lat, lon) of every point where at least three street arms meet, as an array of shape (n, 2).

    Connected OSM ways share the coordinates of their common node, so counting the way segments that end
    in each coordinate gives its number of arms. Where one way just continues as the next there are two
    arms, which is no junction. Only junctions near crawled locations are found, as the payloads hold the
    ways around those locations only.
    """
    # Neighbouring payloads overlap. Counted twice, every point of a way would look like a junction.
    seen_way_ids: set[int] = set()
    arms_per_point: Counter = Counter()
    for payload_file in sorted(payload_dir.glob("*.json")):
        for way in json.loads(payload_file.read_text()).get("elements", []):
            is_street = way.get("type") == "way" and way.get("tags", {}).get("highway") in highways
            if not is_street or way["id"] in seen_way_ids:
                continue
            seen_way_ids.add(way["id"])
            points = [(node["lat"], node["lon"]) for node in way.get("geometry", [])]
            for segment_start, segment_end in zip(points, points[1:]):
                if segment_start != segment_end:   # a zero-length segment from faulty OSM data is no arm
                    arms_per_point[segment_start] += 1
                    arms_per_point[segment_end] += 1
    junctions = [point for point, arms in arms_per_point.items() if arms >= 3]
    return np.array(junctions, dtype=float).reshape(-1, 2)
