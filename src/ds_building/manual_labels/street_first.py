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

"""Street-measurement-first matching for road-quality dataset construction.

This module starts from each street sensor measurement, finds manual labels
recorded nearby and around the same time, and assigns the most frequent of them
to the measurement.
"""

from typing import Any

import pandas as pd
from tqdm import tqdm

from src.ds_building.manual_labels import utils
from src.project_config import MIN_SPEED_KMH


def sort_vehicle_types(df_street: pd.DataFrame, vehicle_type: str) -> pd.DataFrame:
    """Return street measurement rows for one vehicle type.

    Args:
        df_street: Street measurement DataFrame with a `vehicleType` column.
        vehicle_type: Vehicle type string to keep.

    Returns:
        Filtered DataFrame containing only matching vehicle rows.
    """
    return df_street.loc[df_street["vehicleType"] == vehicle_type]


def compute_first_sort_dict(
    df_labels: pd.DataFrame,
    df_vehicle_street: pd.DataFrame,
    speed_threshold: float = MIN_SPEED_KMH,
    radius: float = 5,
    time_window_s: float = 60,
) -> dict[int, pd.DataFrame]:
    """Find nearby manual labels for each street measurement row.

    For each reading above the speed threshold, use a bounding box to narrow
    the search, then check geodesic distance and recording time. Keep the
    distance in metres in the `distance` column to break ties.

    Args:
        df_labels: DataFrame containing manual labels with `lat`, `lon`, `label`,
            and `timestamp`.
        df_vehicle_street: Street measurement DataFrame already filtered to one
            vehicle type.
        speed_threshold: Speed in km/h that a reading must exceed.
        radius: Maximum accepted point-to-point distance in metres.
        time_window_s: Maximum absolute time difference between street row and
            label, in seconds.

    Returns:
        Dict mapping street-row indices to nearby manual-label rows.
    """
    first_sort_dict = {}

    moving = df_vehicle_street.loc[df_vehicle_street["speed"] > speed_threshold]
    for i in tqdm(moving.index, disable=moving.empty):
        candidates = utils.nearby_rows(
            df_labels, moving.at[i, "lat"], moving.at[i, "lon"], radius, keep_distance=True
        )
        first_sort_dict[i] = utils.filter_by_time_window(
            candidates, moving.at[i, "timestamp"], time_window_s
        )

    return first_sort_dict


def compute_vehicle_type_dict(
    df_labels: pd.DataFrame,
    df_street: pd.DataFrame,
    speed_threshold: float = MIN_SPEED_KMH,
    radius: float = 5,
    time_window_s: float = 60,
) -> dict[str, dict[int, pd.DataFrame]]:
    """Build nearby-label mappings for each supported vehicle type.

    Args:
        df_labels: DataFrame containing manual label points.
        df_street: DataFrame containing all street measurements.
        speed_threshold: Speed in km/h that a reading must exceed.
        radius: Maximum accepted point-to-point distance in metres.
        time_window_s: Maximum absolute time difference between street row and
            label, in seconds.

    Returns:
        Nested dict keyed by vehicle type and then street-row index.
    """
    matches = {}
    for vehicle_type in utils.VEHICLE_TYPES:
        readings = sort_vehicle_types(df_street, vehicle_type)
        matches[vehicle_type] = compute_first_sort_dict(
            df_labels,
            readings,
            speed_threshold=speed_threshold,
            radius=radius,
            time_window_s=time_window_s,
        )
    return matches


def most_frequent_label(labels: pd.DataFrame) -> Any:
    """Return the most common label, breaking ties by the nearest label.

    Args:
        labels: Nearby manual-label rows with `label` and `distance` columns.

    Returns:
        Label value with the highest occurrence count. If several labels are
        equally common, the one belonging to the nearest label point wins.
    """
    counts = labels["label"].value_counts()
    tied_labels = counts[counts == counts.max()].index
    candidates = labels.loc[labels["label"].isin(tied_labels)]
    return candidates.loc[candidates["distance"].idxmin(), "label"]


def create_data_set(
    df_street: pd.DataFrame,
    vehicle_type_dict: dict[str, dict[int, pd.DataFrame]],
    mapping_procedure: str,
    vehicle_type: str = "Car",
) -> list[dict[str, Any]]:
    """Create one labelled example per matched sensor reading.

    Assign the most frequent matching rating. If several classes tie, use
    the nearest rating among those classes.

    Args:
        df_street: Street measurement DataFrame containing vibration columns.
        vehicle_type_dict: Nested vehicle type mapping returned by
            `compute_vehicle_type_dict`.
        mapping_procedure: Only `mostfrequent` is supported. Other values return an empty list.
        vehicle_type: Vehicle type to extract from `vehicle_type_dict`.

    Returns:
        List of dicts with flat `vibration_x`, `vibration_y`, `vibration_z`,
        `speed`, `label`, `lon`, `lat`, and `timestamp` fields.
    """
    if mapping_procedure != "mostfrequent":
        return []

    return [
        utils.labeled_reading(df_street.loc[i], most_frequent_label(labels))
        for i, labels in vehicle_type_dict[vehicle_type].items()
        if not labels.empty
    ]
