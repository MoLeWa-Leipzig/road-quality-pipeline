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

"""Shared input, spatial matching and output helpers for manual labels."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from geopy import distance

# Lower bounds for metres per degree on WGS84, so the coarse box never
# undercuts the geodesic radius check that follows it.
METRES_PER_DEGREE_LAT = 110_574.0
METRES_PER_DEGREE_LON_AT_EQUATOR = 111_319.0

VEHICLE_TYPES = ("Car", "Bike", "E-Scooter")


def load_data(path: str) -> pd.DataFrame:
    """Load one CSV file or all CSV files in a directory.

    Args:
        path: Path to a CSV file or directory of CSV files.

    Returns:
        DataFrame with `timestamp` converted to pandas datetime values.
    """
    input_path = Path(path)
    if input_path.is_dir():
        csv_files = sorted(input_path.glob("*.csv"))
        if not csv_files:
            raise ValueError(f"No CSV files found in directory: {path}")
        df = pd.concat([pd.read_csv(file_path) for file_path in csv_files], ignore_index=True)
    else:
        df = pd.read_csv(input_path)

    df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601")
    return df


def compute_coarse_box(radius: float, lat: float) -> tuple[float, float]:
    """Return latitude/longitude half-widths in degrees covering `radius` metres.

    The box is used as a cheap prefilter before the exact geodesic distance
    check, so it must be at least as large as the radius in every direction.
    The longitude half-width grows with latitude.

    Args:
        radius: Matching radius in metres.
        lat: Latitude of the box centre in degrees.

    Returns:
        Tuple of `(lat_threshold, lon_threshold)` in degrees.
    """
    lat_threshold = radius / METRES_PER_DEGREE_LAT
    lon_threshold = radius / (METRES_PER_DEGREE_LON_AT_EQUATOR * np.cos(np.radians(lat)))
    return lat_threshold, lon_threshold


def nearby_rows(
    rows: pd.DataFrame,
    lat: float,
    lon: float,
    radius: float,
    *,
    keep_distance: bool = False,
) -> pd.DataFrame:
    """Filter by bounding box and geodesic radius in metres.

    Street-first matching also needs distances to break ties between labels.
    """
    lat_limit, lon_limit = compute_coarse_box(radius, lat)
    candidates = rows.loc[
        ((rows["lat"] - lat).abs() < lat_limit)
        & ((rows["lon"] - lon).abs() < lon_limit)
    ]
    distances = np.array([
        compute_distance(y, x, lat, lon).m
        for y, x in zip(candidates["lat"], candidates["lon"])
    ])
    if keep_distance:
        candidates = candidates.assign(distance=distances)
    return candidates.loc[distances <= radius]


def filter_by_time_window(
    candidates: pd.DataFrame,
    reference_timestamp: pd.Timestamp,
    time_window_s: float,
) -> pd.DataFrame:
    """Keep candidate rows recorded within `time_window_s` seconds of a reference time.

    Labels and street measurements come from phones travelling in the same car, so
    a label is only matched to measurements taken around the same moment. This
    excludes other passes over the same spot and measurements from other drives.

    Args:
        candidates: DataFrame of candidate rows with a `timestamp` column.
        reference_timestamp: Timestamp of the label or street row being matched.
        time_window_s: Maximum absolute time difference in seconds.

    Returns:
        Filtered DataFrame of candidate rows.
    """
    time_diff = (candidates["timestamp"] - reference_timestamp).abs()
    return candidates.loc[time_diff <= pd.Timedelta(seconds=time_window_s)]


def compute_distance(lat_1: float, lon_1: float, lat_2: float, lon_2: float) -> distance.Distance:
    """Calculate the geodesic distance between two latitude/longitude points.

    Args:
        lat_1: Latitude of the first point.
        lon_1: Longitude of the first point.
        lat_2: Latitude of the second point.
        lon_2: Longitude of the second point.

    Returns:
        geopy distance object for the two coordinates.
    """
    return distance.distance((lat_1, lon_1), (lat_2, lon_2))


def labeled_reading(reading: pd.Series, label: Any) -> dict[str, Any]:
    """Pair a sensor reading or averaged profile with its manual label."""
    return {
        "vibration_x": reading["vibration_x"],
        "vibration_y": reading["vibration_y"],
        "vibration_z": reading["vibration_z"],
        "speed": reading["speed"],
        "label": label,
        "lon": reading["lon"],
        "lat": reading["lat"],
        "timestamp": reading["timestamp"],
    }
