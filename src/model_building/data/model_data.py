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

from dataclasses import dataclass, field

import pandas as pd

DEFAULT_SHUFFLE_RANDOM_STATE = 42


@dataclass(frozen=True)
class ModelDataSizeSummary:
    """Source-aware row counts for model train, test, and validation splits."""

    manual_train_size: int
    osm_train_size: int
    total_train_size: int

    manual_test_size: int
    osm_test_size: int
    total_test_size: int

    manual_val_size: int
    osm_val_size: int
    total_val_size: int


@dataclass(frozen=True)
class ModelData:
    """Container for train, test, and optional validation splits used by models."""
    test_case_id: str
    random_state: int

    manual_train_x: pd.DataFrame
    manual_train_y: pd.Series
    osm_train_x: pd.DataFrame
    osm_train_y: pd.Series

    # only manual data anyway
    test_x: pd.DataFrame
    test_y: pd.Series

    # optional for ann
    manual_val_x: pd.DataFrame = field(default_factory=pd.DataFrame)
    manual_val_y: pd.Series = field(default_factory=pd.Series)
    osm_val_x: pd.DataFrame = field(default_factory=pd.DataFrame)
    osm_val_y: pd.Series = field(default_factory=pd.Series)

    # sensor-reading ids of the training rows, aligned by index; keep all rows of
    # one reading on the same side when the training data is split again
    manual_train_groups: pd.Series = field(default_factory=pd.Series)
    osm_train_groups: pd.Series = field(default_factory=pd.Series)

    @staticmethod
    def _combine_and_shuffle_xy(
        x_parts: list[pd.DataFrame],
        y_parts: list[pd.Series],
        random_state: int = DEFAULT_SHUFFLE_RANDOM_STATE,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Apply the same row order to features and targets from both sources."""
        pairs = [
            (x_part, y_part)
            for x_part, y_part in zip(x_parts, y_parts)
            if not x_part.empty and not y_part.empty
        ]
        if not pairs:
            return pd.DataFrame(), pd.Series()

        x = pd.concat([pair[0] for pair in pairs], ignore_index=True)
        y = pd.concat([pair[1] for pair in pairs], ignore_index=True)

        if len(y) <= 1:
            return x, y

        order = y.sample(frac=1, random_state=random_state).index
        return x.iloc[order].reset_index(drop=True), y.iloc[order].reset_index(drop=True)

    def get_train_xy(self) -> tuple[pd.DataFrame, pd.Series]:
        """Combine and shuffle the training features and targets together for one fit."""
        return self._combine_and_shuffle_xy(
            [self.manual_train_x, self.osm_train_x],
            [self.manual_train_y, self.osm_train_y],
        )

    def get_train_x(self) -> pd.DataFrame:
        """Return the combined manual and OSM training feature matrix."""
        train_x, _ = self.get_train_xy()
        return train_x

    def get_train_y(self) -> pd.Series:
        """Return the combined manual and OSM training label series."""
        _, train_y = self.get_train_xy()
        return train_y

    def get_val_x(self) -> pd.DataFrame:
        """Return the combined manual and OSM validation feature matrix."""
        val_x, _ = self._combine_and_shuffle_xy(
            [self.manual_val_x, self.osm_val_x],
            [self.manual_val_y, self.osm_val_y],
        )
        return val_x

    def get_val_y(self) -> pd.Series:
        """Return the combined manual and OSM validation label series."""
        _, val_y = self._combine_and_shuffle_xy(
            [self.manual_val_x, self.osm_val_x],
            [self.manual_val_y, self.osm_val_y],
        )
        return val_y

    def get_dataset_sizes(self) -> ModelDataSizeSummary:
        """Return source-aware row counts for all model-data splits."""
        manual_train_size = len(self.manual_train_y.index)
        osm_train_size = len(self.osm_train_y.index)
        manual_test_size = len(self.test_y.index)
        osm_test_size = 0
        manual_val_size = len(self.manual_val_y.index)
        osm_val_size = len(self.osm_val_y.index)

        return ModelDataSizeSummary(
            manual_train_size=manual_train_size,
            osm_train_size=osm_train_size,
            total_train_size=manual_train_size + osm_train_size,
            manual_test_size=manual_test_size,
            osm_test_size=osm_test_size,
            total_test_size=manual_test_size + osm_test_size,
            manual_val_size=manual_val_size,
            osm_val_size=osm_val_size,
            total_val_size=manual_val_size + osm_val_size,
        )
