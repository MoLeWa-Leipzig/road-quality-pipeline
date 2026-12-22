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

"""Readings within the radius around the centre, on car-drivable roads and outside excluded areas."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import shapely
from shapely.geometry import shape

from src.data_visualisation.geo import distance_m

EMPTY_AREAS = '{"type": "FeatureCollection", "features": []}'


def within_radius(readings: pd.DataFrame, lat: float, lon: float, radius_km: float) -> pd.DataFrame:
    """Readings at most ``radius_km`` from (lat, lon)."""
    return readings.loc[distance_m(readings["latitude"], readings["longitude"], lat, lon) <= radius_km * 1000]


def on_car_roads(readings: pd.DataFrame, road_locations: Path, max_distance_m: float) -> pd.DataFrame:
    """Readings whose location has a car-drivable OSM way within ``max_distance_m``.

    ``road_locations`` is the OSM pipeline's ``labeled_locations.parquet``: one row per crawled raw
    location with a car-drivable way within MAX_POINT_DISTANCE_M, and that way's distance. Readings in
    buildings, courtyards, on parking lots or on footpaths away from roads have no row and are dropped.
    So are readings at locations that were never crawled; crawl new raw files first.
    """
    crawled_locations = pd.read_parquet(road_locations, columns=["lat", "lon", "distance"])
    near_a_road = crawled_locations.loc[crawled_locations["distance"] <= max_distance_m, ["lat", "lon"]]
    # The OSM pipeline crawled the raw coordinates, so a reading matches its location exactly.
    road_coordinates = pd.MultiIndex.from_frame(near_a_road, names=["latitude", "longitude"])
    reading_coordinates = pd.MultiIndex.from_frame(readings[["latitude", "longitude"]])
    return readings.loc[reading_coordinates.isin(road_coordinates)]


def outside_excluded_areas(readings: pd.DataFrame, areas_file: Path) -> pd.DataFrame:
    """Readings outside every polygon of the GeoJSON FeatureCollection ``areas_file``; its border counts as inside.

    The file lists places that must never be published, such as the streets around a driver's home. It
    points at those places itself, so it lives in the git-ignored data folder and is required: a sample
    written without it would publish them.
    """
    if not areas_file.exists():
        raise FileNotFoundError(f"{areas_file} is missing. It lists the areas never to publish; "
                                f"to exclude none, write {EMPTY_AREAS} to it.")
    features = json.loads(areas_file.read_text())["features"]
    excluded_area = shapely.union_all([shape(feature["geometry"]) for feature in features])
    # intersects, unlike contains, counts readings on the border as inside.
    inside = shapely.intersects_xy(excluded_area, readings["longitude"].to_numpy(), readings["latitude"].to_numpy())
    return readings.loc[~inside]
