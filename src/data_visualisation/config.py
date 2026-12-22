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

"""Settings, input and output paths, and the output layout of the sample."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.ds_building.open_street_map_data.api.parameter_settings import (HIGHWAY_ALLOWED_CAR_STREETS,
                                                                         MAX_POINT_DISTANCE_M)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OSM_STEPS_DIR = PROJECT_ROOT / "data" / "open_street_map" / "label_steps"

SAMPLE_FILE = "road_quality_points_{language}.csv"
SUMMARY_FILE = "road_quality_points_summary.json"
OUTPUT_COLUMNS = ["date", "latitude", "longitude", "label_continuous", "label_discrete"]
# Published column name per language; one sample CSV is written per language. A new language needs a name
# for every column in OUTPUT_COLUMNS.
COLUMN_NAMES = {
    "en": {column: column for column in OUTPUT_COLUMNS},
    "de": {"date": "Datum", "latitude": "Breitengrad", "longitude": "Längengrad",
           "label_continuous": "Kontinuierliches Label", "label_discrete": "Diskretes Label"},
}

# (lat, lon) of Leipzig's market square in the historic city centre; the default centre of the sample area.
LEIPZIG_MARKET_SQUARE = (51.3405, 12.3747)

# Way types that form the street network for junctions. Meeting a driveway or parking aisle (service),
# a field track or a passing place is no junction a route could branch at.
NO_JUNCTION_HIGHWAYS = ("service", "track", "passing_place")
JUNCTION_HIGHWAYS = tuple(highway for highway in HIGHWAY_ALLOWED_CAR_STREETS if highway not in NO_JUNCTION_HIGHWAYS)


@dataclass(frozen=True)
class SampleConfig:
    """Settings that decide which readings end up in the sample.

    Attributes:
        centre_lat: Latitude of the centre of the sample area in degrees, by default Leipzig's market square.
        centre_lon: Longitude of the centre of the sample area in degrees, by default Leipzig's market square.
        radius_km: Readings farther than this from the centre are dropped.
        trip_gap_s: A pause longer than this between two readings of one device starts a new trip.
        junction_min_m: A junction counts only this far along the trip from its start or end.
        junction_snap_m: A reading this close to a junction counts as passing it.
        cell_m: Grid size in metres; at most one reading per cell is kept.
        max_road_distance_m: Maximum distance to the nearest car-drivable OSM way.
        coordinate_decimals: Decimals kept for latitude and longitude (5 is about 1 m).
        label_decimals: Decimals kept for label_continuous; label_discrete is derived from the rounded value.
        seed: Seed for choosing the reading kept per cell.
    """

    centre_lat: float = LEIPZIG_MARKET_SQUARE[0]
    centre_lon: float = LEIPZIG_MARKET_SQUARE[1]
    radius_km: float = 30.0
    trip_gap_s: float = 300.0
    junction_min_m: float = 50.0
    junction_snap_m: float = 10.0
    cell_m: float = 10.0
    max_road_distance_m: float = float(MAX_POINT_DISTANCE_M)
    coordinate_decimals: int = 5
    label_decimals: int = 3
    seed: int = 0

    def __post_init__(self) -> None:
        must_be_positive = (self.radius_km, self.trip_gap_s, self.junction_snap_m, self.max_road_distance_m,
                            self.cell_m)
        if min(must_be_positive) <= 0 or self.junction_min_m < 0:
            raise ValueError("Radius, trip gap, junction snap distance, road distance and cell size must be positive, "
                             "the junction minimum distance non-negative.")
        if self.max_road_distance_m > MAX_POINT_DISTANCE_M:
            raise ValueError(f"max_road_distance_m cannot exceed {MAX_POINT_DISTANCE_M} m: the OSM pipeline "
                             "only stores locations within that distance of a car-drivable way.")


@dataclass(frozen=True)
class SamplePaths:
    """Where the sample reads its inputs and writes its output.

    Attributes:
        raw_dir: Raw street measurements, as used by the dataset-building pipelines.
        road_locations: Locations with a car-drivable OSM way nearby, written by the OSM pipeline.
        payload_dir: Overpass responses saved by the OSM pipeline, with the geometry of the ways.
        excluded_areas: Polygons never to publish, such as the streets around a driver's home.
        winner_model: Logged MLflow package of the winning configuration of the model study.
        output_dir: Folder the sample and its summary are written to.
    """

    raw_dir: Path = PROJECT_ROOT / "data" / "molewa" / "raw"
    road_locations: Path = OSM_STEPS_DIR / "labeled_location_data" / "labeled_locations.parquet"
    payload_dir: Path = OSM_STEPS_DIR / "raw_api_data" / "payloads"

    excluded_areas: Path = PROJECT_ROOT / "data" / "data_visualisation" / "input" / "excluded_areas.geojson"
    winner_model: Path = PROJECT_ROOT / "data" / "analytics" / "input" / "winner_model"
    output_dir: Path = PROJECT_ROOT / "data" / "data_visualisation" / "output"
