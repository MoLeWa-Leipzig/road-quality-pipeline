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

"""Space, time and observation units in the three manual matching procedures."""

import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO

import pandas as pd

from src.ds_building.manual_labels.run_manual_ds_build import (
    ManualLabelsConfig,
    build_labels_first_dataset,
    build_street_first_dataset,
    validate_config,
)

START = pd.Timestamp("2025-01-01")
CONFIG = ManualLabelsConfig("", "", "", mapping_procedure="single")


def label(value="good", offset=0, lon=15.0):
    return dict(label=value, lon=lon, lat=51.0, timestamp=START + pd.Timedelta(seconds=offset))


def reading(offset=0, lat=51.0, lon=15.0, speed=20, vehicle="Car", z=10):
    return dict(timestamp=START + pd.Timedelta(seconds=offset), lat=lat, lon=lon,
                speed=speed, vehicleType=vehicle, vibration_x=1, vibration_y=2, vibration_z=z)


def match(labels, readings, procedure="single"):
    street_first = procedure == "mostfrequent"
    config = replace(CONFIG, mapping_type="street_first" if street_first else "labels_first",
                     mapping_procedure=procedure)
    build = build_street_first_dataset if street_first else build_labels_first_dataset
    with redirect_stdout(None), redirect_stderr(StringIO()):
        return build(pd.DataFrame(labels), pd.DataFrame(readings), config)


class ManualMatchingTest(unittest.TestCase):
    def test_time_window_includes_both_endpoints_but_excludes_another_pass(self):
        """Both matching directions must accept offsets of ±60 seconds and reject ±61 seconds."""
        readings = [reading(t) for t in (-61, -60, 60, 61)]
        for mode in ("single", "mostfrequent"):
            with self.subTest(mode=mode):
                rows = match([label()], readings, mode)
                self.assertCountEqual([r["timestamp"] for r in rows], [r["timestamp"] for r in readings[1:3]])

    def test_radius_uses_geodesic_distance_after_box_filtering(self):
        """Reject a point inside the search box when its actual distance exceeds five metres."""
        # At 51 degrees north the first point is 4.9 m east. The second is
        # inside the coordinate box but beyond 5 m on the diagonal.
        readings = [reading(lon=15.00007), reading(lon=15.00006, lat=51.00003)]
        for mode in ("single", "mostfrequent"):
            with self.subTest(mode=mode):
                rows = match([label()], readings, mode)
                self.assertEqual([r["lon"] for r in rows], [15.00007])

    def test_only_cars_strictly_above_three_kmh_are_used(self):
        """Apply the same vehicle and speed criteria to all three manual datasets."""
        readings = [reading(speed=3), reading(vehicle="Bike"), reading(speed=3.01)]
        for mode in ("single", "average", "mostfrequent"):
            with self.subTest(mode=mode):
                self.assertEqual([r["speed"] for r in match([label()], readings, mode)], [3.01])

    def test_no_eligible_car_gives_no_matches(self):
        """Return an empty result without looking up a first match when all cars are stationary."""
        for mode in ("single", "average", "mostfrequent"):
            with self.subTest(mode=mode):
                self.assertEqual(match([label()], [reading(speed=0)], mode), [])

    def test_single_keeps_both_labels_for_one_reading(self):
        """Preserve conflicting ratings as separate training examples in single mode."""
        rows = match([label("good"), label("bad")], [reading()])
        self.assertCountEqual([r["label"] for r in rows], ["good", "bad"])

    def test_average_uses_only_the_matching_readings_for_each_label(self):
        """Exclude later passes from the mean and skip ratings with no matching readings."""
        rows = match([label(), label(offset=300)], [
            reading(-2, speed=10, z=9), reading(2, lon=15.00002, speed=30, z=13),
            reading(90, speed=70, z=20),
        ], "average")
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertAlmostEqual(row["lon"], 15.00001)
        self.assertEqual(row["timestamp"], START)
        self.assertEqual(row["speed"], 20)
        self.assertEqual(row["vibration_z"], 11)
        self.assertEqual(row["label"], "good")

    def test_majority_wins_even_when_the_nearest_label_disagrees(self):
        """Use distance only to resolve ties, so a nearby outlier cannot override the majority."""
        labels = [label("bad"), label(lon=15.00004), label(lon=15.00005)]
        self.assertEqual(match(labels, [reading()], "mostfrequent")[0]["label"], "good")

    def test_tie_uses_the_nearest_label_among_the_most_frequent_classes(self):
        """Break a tie between two classes without admitting a closer third class with fewer votes."""
        labels = [label("bad", lon=15.00004), label("bad", lon=15.00005),
                  label("medium", lon=15.00001), label("medium", lon=15.00006), label("good")]
        self.assertEqual(match(labels, [reading()], "mostfrequent")[0]["label"], "medium")

    def test_incompatible_mapping_direction_is_rejected(self):
        """Catch a misconfigured street-first run before it silently produces an empty dataset."""
        with self.assertRaises(ValueError):
            validate_config(replace(CONFIG, mapping_type="street_first"))
