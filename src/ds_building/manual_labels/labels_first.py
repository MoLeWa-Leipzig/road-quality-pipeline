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

"""Match each manual rating to nearby sensor readings.

Filter readings by speed, distance, vehicle type and recording time.
Keep each match separately or average the readings for each rating.
"""

from typing import Any

import pandas as pd

from src.ds_building.manual_labels import utils
from src.project_config import MIN_SPEED_KMH


def compute_first_sort_dict(
    df_labels: pd.DataFrame,
    df_street: pd.DataFrame,
    speed_threshold: float = MIN_SPEED_KMH,
    radius: float = 5,
) -> dict[int, pd.DataFrame]:
    """Find nearby street rows for each manual label point.

    Applies a coarse longitude/latitude bounding-box filter sized to `radius`,
    requires street rows to exceed `speed_threshold`, and then removes candidates
    farther than `radius` metres by geodesic distance.

    Args:
        df_labels: DataFrame containing manual label points with `lat` and `lon`.
        df_street: DataFrame containing street measurements with coordinates and speed.
        speed_threshold: Speed in km/h that a reading must exceed.
        radius: Maximum accepted point-to-point distance in metres.

    Returns:
        Dict mapping each label's row position to a DataFrame of nearby street rows.
    """
    moving = df_street.loc[df_street["speed"] > speed_threshold]
    return {
        i: utils.nearby_rows(moving, lat, lon, radius)
        for i, (lat, lon) in enumerate(zip(df_labels["lat"], df_labels["lon"]))
    }


def compute_vehicle_dict(
    first_sort_dict: dict[int, pd.DataFrame], vehicle_type: str
) -> dict[int, pd.DataFrame]:
    """Filter each label's candidate street rows to a single vehicle type.

    Args:
        first_sort_dict: Mapping from label row position to nearby street measurement rows.
        vehicle_type: Vehicle type string to keep, such as `Car`, `Bike`, or
            `E-Scooter`.

    Returns:
        Dict with the same keys as `first_sort_dict`, where each value contains
        only rows matching `vehicle_type`.
    """
    return {
        i: rows.loc[rows["vehicleType"] == vehicle_type]
        for i, rows in first_sort_dict.items()
    }


def compute_vehicle_type_dict(
    df_labels: pd.DataFrame,
    first_sort_dict: dict[int, pd.DataFrame],
    time_window_s: float = 60,
) -> dict[str, dict[int, pd.DataFrame]]:
    """Build candidate street-row mappings for all supported vehicle types.

    Candidate rows are grouped by vehicle type and filtered to keep only rows whose
    timestamp lies within `time_window_s` seconds of the label point's own
    timestamp. Labels left without candidates are omitted.

    Args:
        df_labels: DataFrame of manual labels containing a `timestamp` column.
        first_sort_dict: Mapping from label row position to nearby street measurement rows.
        time_window_s: Maximum absolute time difference between label and street
            row, in seconds.

    Returns:
        Nested dict keyed by vehicle type and then label row position.
    """
    vehicle_type_dict = {}
    for vehicle_type in utils.VEHICLE_TYPES:
        vehicle_type_dict[vehicle_type] = {}
        for i, rows in compute_vehicle_dict(first_sort_dict, vehicle_type).items():
            candidates = utils.filter_by_time_window(
                rows, df_labels["timestamp"].iloc[i], time_window_s
            )
            if not candidates.empty:
                vehicle_type_dict[vehicle_type][i] = candidates
    return vehicle_type_dict


def _average_reading(rows: pd.DataFrame) -> pd.Series:
    """Average sensor values, position and recording time for one label."""
    fields = ("vibration_x", "vibration_y", "vibration_z", "speed", "lon", "lat", "timestamp")
    return pd.Series({field: rows[field].mean() for field in fields})


def create_data_set(
    df_labels: pd.DataFrame,
    vehicle_type_dict: dict[str, dict[int, pd.DataFrame]],
    mapping_procedure: str = "single",
    vehicle_type: str = "Car",
) -> list[dict[str, Any]]:
    """Build labelled examples from the readings matched to each manual rating.

    Args:
        df_labels: DataFrame of manual labels containing a `label` column.
        vehicle_type_dict: Nested vehicle type mapping returned by
            `compute_vehicle_type_dict`.
        mapping_procedure: `single` keeps one row per reading and rating pair.
            `average` keeps one row per matched rating, averaging vibration,
            speed, location and timestamp across its readings.
        vehicle_type: Vehicle type to extract from `vehicle_type_dict`.

    Returns:
        List of dicts with flat `vibration_x`, `vibration_y`, `vibration_z`,
        `speed`, `label`, `lon`, `lat`, and `timestamp` fields.

    Raises:
        ValueError: If `mapping_procedure` is not `single` or `average`.
    """
    if mapping_procedure not in {"single", "average"}:
        raise ValueError(
            f"Unsupported labels_first mapping_procedure '{mapping_procedure}'. "
            "Use 'single' or 'average'."
        )

    data_set = []
    for i, rows in vehicle_type_dict[vehicle_type].items():
        label = df_labels["label"].iloc[i]
        if mapping_procedure == "single":
            data_set.extend(utils.labeled_reading(row, label) for _, row in rows.iterrows())
        else:
            data_set.append(utils.labeled_reading(_average_reading(rows), label))
    return data_set
