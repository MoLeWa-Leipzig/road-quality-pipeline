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

"""Vibration features and road-quality classes shared by training and inference."""

import pandas as pd

GRAVITY = 9.813  # m/s²
VIBRATION_COLUMNS = ["vibration_x", "vibration_y", "vibration_z"]
VIBRATION_MAGNITUDE_COLUMN = "vibration_magnitude"
SPEED_COLUMN = "speed"

SCORE_EXPONENTS = {
    "score_mild": 0.5,
    "score_standard": 1.0,
    "score_strict": 2.0,
}

# Column order in the saved feature tables.
FEATURE_COLS = [
    "vibration_x",
    "vibration_y",
    "vibration_z",
    "vibration_magnitude",
    "speed",
    "score_mild",
    "score_standard",
    "score_strict",
]

CLASS_NAMES = ("good", "medium", "bad")


def _calc_vib_magnitude(df: pd.DataFrame) -> pd.Series:
    """Calculate non-negative vibration magnitude after subtracting gravity."""
    x = df["vibration_x"]
    y = df["vibration_y"]
    z = df["vibration_z"]
    magnitude = (x**2 + y**2 + z**2) ** 0.5
    return (magnitude - GRAVITY).clip(lower=0)


def _damage_score(magnitude: pd.Series, speed: pd.Series, exponent: float) -> pd.Series:
    """Normalise vibration by speed in km/h, leaving non-positive speeds unscored."""
    positive_speed = speed.where(speed > 0)
    return magnitude / positive_speed**exponent


def add_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Add vibration magnitude and mild, standard and strict scores to a copy of the readings."""
    required_cols = VIBRATION_COLUMNS + [SPEED_COLUMN]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {', '.join(missing_cols)}")

    scored_df = df.copy()
    magnitude = _calc_vib_magnitude(df)
    speed = df[SPEED_COLUMN]

    scored_df[VIBRATION_MAGNITUDE_COLUMN] = magnitude
    for score_name, exponent in SCORE_EXPONENTS.items():
        scored_df[score_name] = _damage_score(magnitude, speed, exponent)

    return scored_df


def _classify(value: float) -> int:
    """Assign a continuous road-quality score to one of the three classes."""
    if value < 0.5:
        return 0  # good
    if value < 1.5:
        return 1  # medium
    return 2  # bad


def label_discrete_from_continuous(label_col: pd.Series) -> pd.Series:
    """Convert continuous labels to numeric classes for evaluation."""
    if label_col.isna().any():
        raise ValueError("Cannot classify missing road-quality labels.")
    return label_col.map(_classify)


def label_category_from_continuous(label_col: pd.Series) -> pd.Series:
    """Return the corresponding class names for stratified sampling."""
    classes = label_discrete_from_continuous(label_col)
    return classes.map(lambda code: CLASS_NAMES[code])
