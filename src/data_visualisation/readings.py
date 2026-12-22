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

"""Car readings from the raw street measurements, and the moving ones among them."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.ds_building.manual_labels.utils import load_data
from src.model_building.features.features import SPEED_COLUMN, VIBRATION_COLUMNS
from src.project_config import MIN_SPEED_KMH, VEHICLE_TYPE

# Raw column -> sample column. Keep only the fields needed after filtering by vehicle type.
# The device hash separates trips and is dropped before export.
RAW_COLUMNS = {"deviceHash": "device", "timestamp": "timestamp", "lat": "latitude", "lon": "longitude",
               **{sensor_column: sensor_column for sensor_column in VIBRATION_COLUMNS + [SPEED_COLUMN]}}
NUMERIC_COLUMNS = ["latitude", "longitude", *VIBRATION_COLUMNS, SPEED_COLUMN]


def load_car_readings(raw_dir: Path) -> pd.DataFrame:
    """Readings of VEHICLE_TYPE from all CSVs in ``raw_dir``, reduced to device, time, position and sensor values.

    Readings without a device hash are grouped as one ``unknown`` device. Rows with a missing or
    non-numeric value are dropped.
    """
    raw_readings = load_data(str(raw_dir))
    is_car_reading = raw_readings["vehicleType"] == VEHICLE_TYPE
    car_readings = raw_readings.loc[is_car_reading, list(RAW_COLUMNS)].rename(columns=RAW_COLUMNS)
    car_readings["device"] = car_readings["device"].fillna("unknown")
    car_readings[NUMERIC_COLUMNS] = car_readings[NUMERIC_COLUMNS].apply(pd.to_numeric, errors="coerce")
    return car_readings.dropna(subset=NUMERIC_COLUMNS + ["timestamp"]).reset_index(drop=True)


def keep_moving(readings: pd.DataFrame) -> pd.DataFrame:
    """Readings faster than MIN_SPEED_KMH, the threshold the model was trained with."""
    return readings.loc[readings[SPEED_COLUMN] > MIN_SPEED_KMH]
