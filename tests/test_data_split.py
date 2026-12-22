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

"""Grouped hold-outs and training sources for manual and OSM experiments."""

import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from src.model_building.config.experiment_config import ExperimentConfig
from src.model_building.config.model_config import ANNModelConfig
from src.model_building.data.data_split import (
    build_stratified_shuffle_split_datasets,
    get_reading_ids,
    split_data_for_test_case,
    split_model_data_for_validation,
)
from src.model_building.data.data_test_cases import get_test_dataset_configurations


def _measurements(n: int) -> pd.DataFrame:
    # Speed uniquely identifies a synthetic reading, independently of the grouping key.
    return pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=n, freq="s"),
        "longitude": 15.0, "latitude": 51.0,
        "speed": np.arange(n) + 4, "label": np.arange(n) % 3,
    })


def _scenario(case_type: str, manual: pd.DataFrame, osm: pd.DataFrame, all_osm: bool = False):
    config = ExperimentConfig(
        experiment_name="test", case_type=case_type, all_osm_data=None if case_type == "A" else all_osm,
        cross_validation_k=3, ds_version="test", feature_set_name="speed", features=["speed"],
        model="Linear", test_set_percentage=0.3,
    )
    datasets = {"manual": {"mappingproceduresingle": manual}, "osm": {"sm1_surf1_c1": osm}}
    case, = get_test_dataset_configurations(datasets, config)
    return case, config


class SplitTest(unittest.TestCase):
    def setUp(self):
        manual = _measurements(60)
        self.manual = pd.concat([manual, manual], ignore_index=True)
        self.osm = _measurements(180)
        self.osm["label"] = self.osm.label + 0.1

    def split(self, case_type="B", all_osm=False):
        return split_data_for_test_case(*_scenario(case_type, self.manual, self.osm, all_osm))

    def test_identifier_uses_timestamp_and_both_coordinates_but_ignores_label_and_index(self):
        """Group alternative ratings of one reading while distinguishing changes in time or position."""
        row = _measurements(1)
        rows = pd.concat([row, row.assign(label=2), row.assign(latitude=52), row.assign(longitude=16),
                          row.assign(timestamp=row.timestamp + pd.Timedelta(seconds=1))], ignore_index=True)
        keys = get_reading_ids(rows)
        self.assertEqual(keys.iloc[0], keys.iloc[1])
        self.assertEqual(keys.nunique(), 4)

    def test_stratification_draws_whole_groups_even_with_conflicting_labels(self):
        """Apply the test fraction to distinct readings and keep all their ratings together."""
        self.manual.loc[60, "label"] = 2
        result = self.split("A")
        self.assertEqual(result.test_x.speed.nunique(), 18)
        self.assertEqual(len(result.test_x), 36)
        self.assertTrue(set(result.test_x.speed).isdisjoint(result.manual_train_x.speed))
        classes = (result.test_x.speed.drop_duplicates() - 4) % 3
        self.assertEqual(classes.value_counts().to_dict(), {0: 6, 1: 6, 2: 6})

    def test_manual_test_set_is_identical_across_all_three_cases(self):
        """Compare training sources on the same manual examples and exclude those readings from OSM training."""
        a, b, c = (self.split(t) for t in "ABC")
        self.assertTrue(a.osm_train_x.empty)
        self.assertFalse(b.osm_train_x.empty)
        self.assertTrue(c.manual_train_x.empty)
        pd.testing.assert_frame_equal(a.manual_train_x, b.manual_train_x)
        pd.testing.assert_frame_equal(b.osm_train_x, c.osm_train_x)
        for result in (b, c):
            pd.testing.assert_frame_equal(a.test_x, result.test_x)
            pd.testing.assert_series_equal(a.test_y, result.test_y)
            self.assertTrue(set(result.test_x.speed).isdisjoint(result.osm_train_x.speed))

    def test_osm_sample_matches_manual_size_and_proportions_but_retains_continuous_labels(self):
        """Match the manual class mix without replacing continuous OSM targets with class indices."""
        # Deliberately skew the manual targets so uniform sampling would fail.
        self.manual["label"] = np.tile(np.repeat([0, 1, 2], [30, 20, 10]), 2)
        result = self.split()
        self.assertEqual(len(result.osm_train_y), len(result.manual_train_y))
        self.assertEqual(result.osm_train_y.value_counts().to_dict(), {0.1: 42, 1.1: 28, 2.1: 14})

    def test_sampling_uses_the_configured_label_column(self):
        """Renaming the target must preserve the selected readings and continuous OSM scores."""
        manual = self.manual.rename(columns={"label": "target"})
        osm = self.osm.rename(columns={"label": "target"})
        case, config = _scenario("B", manual, osm)
        result = split_data_for_test_case(case, replace(config, label_column="target"))
        original = self.split("B")
        pd.testing.assert_frame_equal(result.osm_train_x, original.osm_train_x)
        pd.testing.assert_series_equal(result.osm_train_y, original.osm_train_y.rename("target"))

    def test_scarce_class_caps_sample_without_replacement(self):
        """Reduce the whole OSM sample when filling one class would require reusing a reading."""
        # Use only OSM-exclusive readings, with five available examples of class 2.
        extra = self.osm.iloc[60:]
        self.osm = pd.concat([extra[extra.label < 2], extra[extra.label >= 2].head(5)])
        result = self.split()
        self.assertEqual(result.osm_train_y.value_counts().to_dict(), {0.1: 5, 1.1: 5, 2.1: 5})
        self.assertTrue(result.osm_train_x.speed.is_unique)

    def test_shuffling_keeps_targets_paired_with_their_features(self):
        """Preserve every feature and target pair, including duplicates, when mixing both sources."""
        result = self.split()
        manual = list(zip(result.manual_train_x.speed, result.manual_train_y))
        osm = list(zip(result.osm_train_x.speed, result.osm_train_y))
        combined = list(zip(result.get_train_x().speed, result.get_train_y(), strict=True))
        self.assertCountEqual(combined, manual + osm)

    def test_ann_validation_is_disjoint_across_both_sources(self):
        """Keep shared readings on one side of the ANN validation split without losing rows."""
        result = self.split(all_osm=True)
        config = ANNModelConfig(val_set_percentage=0.2, layer_num_first_round=2, layer_num_second_round=1)
        split = split_model_data_for_validation(result, config)
        train = set(split.get_train_x().speed)
        val = set(split.get_val_x().speed)
        self.assertFalse(split.manual_val_x.empty)
        self.assertFalse(split.osm_val_x.empty)
        self.assertTrue(train.isdisjoint(val))
        self.assertTrue((train | val).isdisjoint(split.test_x.speed))
        self.assertCountEqual(list(split.get_train_x().speed) + list(split.get_val_x().speed),
                              result.get_train_x().speed)

    def test_ann_validation_rejects_a_split_too_small_for_all_classes(self):
        """Stop before ANN training when two validation slots cannot cover three classes."""
        self.manual = _measurements(12)
        result = self.split("A")
        config = ANNModelConfig(val_set_percentage=0.2, layer_num_first_round=2, layer_num_second_round=1)

        with self.assertRaisesRegex(ValueError, "stratified ANN validation split"):
            split_model_data_for_validation(result, config)

    def test_repeated_splits_are_distinct_and_reproducible(self):
        """Vary the held-out readings across repeats and reproduce the same groups on a rerun."""
        case, config = _scenario("A", self.manual, self.osm)

        def held_out_groups():
            splits = build_stratified_shuffle_split_datasets(case, config)
            return [frozenset(split.test_x.speed) for split in splits]

        first = held_out_groups()
        self.assertEqual(len(first), config.cross_validation_k)
        self.assertEqual(len(set(first)), config.cross_validation_k)
        self.assertEqual(first, held_out_groups())
