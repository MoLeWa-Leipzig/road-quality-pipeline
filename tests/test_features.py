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

"""Sensor transformations shared by training, augmentation and inference."""

import unittest

import numpy as np
import pandas as pd

from src.data_augmentation.data_augmentation import VibrationAugmenter
from src.model_building.features.features import (
    add_scores,
    label_category_from_continuous,
    label_discrete_from_continuous,
)


class FeatureTest(unittest.TestCase):
    def test_magnitude_uses_all_axes_and_speed_corrections(self):
        """Use a vector of length 13 to check gravity removal and each speed exponent by hand."""
        row = add_scores(pd.DataFrame({
            "vibration_x": [3], "vibration_y": [4], "vibration_z": [12], "speed": [16],
        })).iloc[0]
        magnitude = 13 - 9.813
        self.assertAlmostEqual(row.vibration_magnitude, magnitude)
        self.assertAlmostEqual(row.score_mild, magnitude / 4)
        self.assertAlmostEqual(row.score_standard, magnitude / 16)
        self.assertAlmostEqual(row.score_strict, magnitude / 256)

    def test_magnitude_is_clipped_and_nonpositive_speed_has_no_score(self):
        """Prevent negative vibration magnitudes and undefined divisions from becoming damage scores."""
        df = add_scores(pd.DataFrame({
            "vibration_x": 0, "vibration_y": 0, "vibration_z": [9, 11, 12], "speed": [5, 0, -1],
        }))
        self.assertEqual(df.vibration_magnitude.iloc[0], 0)
        scores = df[["score_mild", "score_standard", "score_strict"]]
        self.assertTrue(scores.iloc[1:].isna().all().all())

    def test_missing_axis_is_reported(self):
        """Identify the missing sensor axis before computing a misleading partial magnitude."""
        with self.assertRaisesRegex(ValueError, "vibration_z"):
            add_scores(pd.DataFrame({"vibration_x": [1], "vibration_y": [2], "speed": [20]}))

    def test_class_boundaries_agree_for_sampling_and_scoring(self):
        """Assign boundary values consistently when sampling by name and scoring by class number."""
        values = pd.Series([-0.1, 0.4999, 0.5, 1.4999, 1.5, 2.1])
        self.assertEqual(label_discrete_from_continuous(values).tolist(), [0, 0, 1, 1, 2, 2])
        self.assertEqual(label_category_from_continuous(values).tolist(),
                         ["good", "good", "medium", "medium", "bad", "bad"])

    def test_missing_target_does_not_become_a_class(self):
        """Reject missing labels before they can distort either the class mix or the reported F1."""
        for classify in (label_discrete_from_continuous, label_category_from_continuous):
            with self.subTest(function=classify.__name__), self.assertRaises(ValueError):
                classify(pd.Series([np.nan]))


class AugmentationTest(unittest.TestCase):
    def setUp(self):
        self.rows = add_scores(pd.DataFrame({
            "vibration_x": 1.0, "vibration_y": 2.0, "vibration_z": [10.0, 11.0, 12.0],
            "speed": [10.0, 20.0, 30.0], "label": ["good", "good", "bad"],
        }))

    def test_rotation_and_reflection_preserve_vector_length(self):
        """Changing sensor orientation must change the components while preserving vibration strength."""
        augmenter = VibrationAugmenter(random_state=42)
        vector = np.array([3.0, 4.0, 12.0])
        for transform in (augmenter.rotate, augmenter.reflect):
            with self.subTest(transform=transform.__name__):
                transformed = transform(vector)
                self.assertFalse(np.allclose(transformed, vector))
                self.assertAlmostEqual(np.linalg.norm(transformed), 13.0)

    def test_seed_reproduces_augmented_rows_and_shuffle(self):
        """Make random transformations and row order reproducible for a given experiment seed."""
        def generate(seed):
            return VibrationAugmenter(balance_strength=1, random_state=seed).augment_dataset(self.rows)

        first = generate(7)
        pd.testing.assert_frame_equal(first, generate(7))
        self.assertFalse(first.equals(generate(8)))

    def test_only_minority_is_copied_and_scores_follow_new_acceleration(self):
        """Retain the original rows and recompute derived features on the jittered minority copy."""
        weights = {"jitter": 1, "rotation": 0, "reflection": 0}
        augmenter = VibrationAugmenter(balance_strength=1, random_state=7, method_probabilities=weights)
        result = augmenter.augment_dataset(self.rows, shuffle=False)
        pd.testing.assert_frame_equal(result.iloc[:3], self.rows)
        self.assertEqual(result.label.tolist(), ["good", "good", "bad", "bad"])
        self.assertNotEqual(result.vibration_magnitude.iloc[2], result.vibration_magnitude.iloc[3])
        pd.testing.assert_frame_equal(result, add_scores(result))

    def test_zero_strength_preserves_input(self):
        """Disabling augmentation must leave the baseline values and row order intact."""
        original = self.rows.copy()
        result = VibrationAugmenter(balance_strength=0).augment_dataset(self.rows)
        pd.testing.assert_frame_equal(result, original)
