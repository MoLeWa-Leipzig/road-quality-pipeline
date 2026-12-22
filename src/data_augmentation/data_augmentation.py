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

"""Label-aware augmentation for three-dimensional vibration measurements."""

import numpy as np
import pandas as pd

from src.model_building.features.features import (
    GRAVITY,
    SCORE_EXPONENTS,
    VIBRATION_COLUMNS,
    VIBRATION_MAGNITUDE_COLUMN,
)


class VibrationAugmenter:
    """Keep original readings and add transformed copies of less frequent labels.

    A balance_strength of 0.5 closes half the gap to the largest class on
    average. A value of 1.0 targets equal counts. The same random_state
    reproduces the copies and shuffle order for a given input order.
    """

    METHODS = ("jitter", "rotation", "reflection")

    def __init__(
        self,
        jitter_std=0.05,
        max_rotation_degrees=15.0,
        balance_strength=0.5,
        method_probabilities=None,
        random_state=None,
    ):
        probabilities = method_probabilities or dict.fromkeys(self.METHODS, 1.0)
        weights = np.asarray([probabilities[name] for name in self.METHODS])

        self.jitter_std = jitter_std
        self.max_rotation_radians = np.deg2rad(max_rotation_degrees)
        self.balance_strength = balance_strength
        self.method_probabilities = weights / weights.sum()
        self.rng = np.random.default_rng(random_state)

    def jitter(self, values) -> np.ndarray:
        """Add independent Gaussian noise to each vibration axis."""
        vector = self.as_vector(values)
        return vector + self.rng.normal(0.0, self.jitter_std, size=3)

    def rotate(self, values) -> np.ndarray:
        """Rotate around a random axis while preserving the vector length."""
        vector = self.as_vector(values)
        axis = self.random_unit_vector()
        angle = self.rng.uniform(-self.max_rotation_radians, self.max_rotation_radians)
        # Rodrigues' rotation formula.
        cos_angle = np.cos(angle)
        sin_angle = np.sin(angle)
        return (
            vector * cos_angle
            + np.cross(axis, vector) * sin_angle
            + axis * np.dot(axis, vector) * (1 - cos_angle)
        )

    def reflect(self, values) -> np.ndarray:
        """Reflect across a random plane through the origin."""
        vector = self.as_vector(values)
        normal = self.random_unit_vector()
        return vector - 2 * np.dot(vector, normal) * normal

    def _copies_per_reading(self, label_count: int, largest_count: int) -> int:
        """Distribute the desired extra copies across readings with the same label."""
        gap = largest_count - label_count
        expected_copies = self.balance_strength * gap / label_count
        copies = int(np.floor(expected_copies))

        # For 1.25 expected copies, add one for sure and a second with 25% probability.
        # Draw once per reading, even for whole counts, to preserve seeded runs.
        if self.rng.random() < expected_copies - copies:
            copies += 1
        return copies

    def augment_dataset(
        self,
        dataset: pd.DataFrame,
        label_column: str = "label",
        shuffle: bool = True,
    ) -> pd.DataFrame:
        """Add transformed copies of underrepresented labels and optionally shuffle."""
        if dataset.empty or self.balance_strength == 0:
            return dataset.copy()

        class_counts = dataset[label_column].value_counts()
        largest_class = int(class_counts.max())
        augmented_rows = []

        for _, row in dataset.iterrows():
            label_count = int(class_counts.loc[row[label_column]])
            copies = self._copies_per_reading(label_count, largest_class)
            for _ in range(copies):
                augmented_rows.append(self.augment_row(row))

        if augmented_rows:
            copies_df = pd.DataFrame(augmented_rows, columns=dataset.columns)
            result = pd.concat([dataset, copies_df], ignore_index=True)
        else:
            result = dataset.copy()

        if shuffle:
            order = self.rng.permutation(len(result))
            result = result.iloc[order]
        return result

    def augment_row(self, row: pd.Series) -> pd.Series:
        """Transform the three vibration axes on a copy and refresh its derived scores."""
        augmented = row.copy()
        values = row.loc[VIBRATION_COLUMNS].to_numpy()
        method_name = self.rng.choice(self.METHODS, p=self.method_probabilities)
        method = {
            "jitter": self.jitter,
            "rotation": self.rotate,
            "reflection": self.reflect,
        }[method_name]
        augmented.loc[VIBRATION_COLUMNS] = method(values)
        self.update_scores(augmented)
        return augmented

    def as_vector(self, values) -> np.ndarray:
        """Convert the three sensor readings to floating-point values."""
        return np.asarray(values, dtype=float)

    def random_unit_vector(self) -> np.ndarray:
        """Sample a direction for a rotation axis or reflection plane normal."""
        vector = self.rng.normal(size=3)
        return vector / np.linalg.norm(vector)

    def update_scores(self, row: pd.Series) -> None:
        """Recompute only the features already present in the input row."""
        score_columns = [name for name in SCORE_EXPONENTS if name in row.index]
        if not score_columns and VIBRATION_MAGNITUDE_COLUMN not in row.index:
            return

        vibration = row.loc[VIBRATION_COLUMNS].to_numpy()
        magnitude = max(0.0, float(np.linalg.norm(vibration)) - GRAVITY)
        if VIBRATION_MAGNITUDE_COLUMN in row.index:
            row[VIBRATION_MAGNITUDE_COLUMN] = magnitude

        if not score_columns:
            return

        speed = float(row["speed"])
        for column in score_columns:
            exponent = SCORE_EXPONENTS[column]
            row[column] = magnitude / speed**exponent if speed > 0 else np.nan
