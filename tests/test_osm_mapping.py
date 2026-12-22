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

"""Offline checks of road selection and the 2 × 3 × 4 OSM label scenarios."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd

from src.ds_building.open_street_map_data.api.run_location_label_mapping import (
    build_location_labels,
    create_location_label,
    filter_relevant_streets,
    find_closest_elements,
)
from src.ds_building.open_street_map_data.datasets.run_osm_ds_build import (
    build_mapped_labels,
    join_labels_to_streets,
)


def way(number, highway, lat, start_lon=14.999, **tags):
    """Create an east-west segment near the synthetic test location."""
    return {
        "type": "way",
        "id": number,
        "tags": {"highway": highway, **tags},
        "geometry": [{"lat": lat, "lon": lon} for lon in (start_lon, 15.001)],
    }


class RoadSelectionTest(unittest.TestCase):
    def test_nearest_drivable_segment_wins_even_if_its_nodes_are_far_away(self):
        """Ignore a closer footway and compare distances to road segments between their nodes."""
        # Road 2 has the nearest node, but road 3 passes closer to the reading.
        ways = [
            way(1, "footway", 51),
            way(2, "primary", 51.00004, start_lon=15),
            way(3, "residential", 51.00001),
        ]
        closest = find_closest_elements({"lat": 51, "lon": 15}, filter_relevant_streets(ways), "test")
        self.assertEqual([road["id"] for _, road in closest], [3])
        self.assertAlmostEqual(closest[0][0], 1.11, delta=0.05)

    def test_six_metre_cutoff_is_inclusive(self):
        """Accept a road exactly six metres away and reject a match one centimetre farther away."""
        point = {"lat": 51, "lon": 15}
        road = {"id": 1, "tags": {"surface": "asphalt"}}
        result = create_location_label(point, [(6, road)], "test", "")
        self.assertEqual(result, {**point, "surface": "asphalt", "smoothness": None, "distance": 6})
        self.assertIsNone(create_location_label(point, [(6.01, road)], "test", ""))

    def test_nearby_ways_vote_once_per_id_and_tag(self):
        """Resolve smoothness independently when two close roads disagree on surface."""
        first = way(1, "primary", 51, surface="asphalt", smoothness="good")
        nearby = way(2, "primary", 51.0000005, surface="gravel", smoothness="good")
        outside = way(3, "primary", 51.000002, surface="asphalt", smoothness="bad")
        point = {"lat": 51, "lon": 15}
        # Only the first two distinct roads fall within the 10 cm margin.
        ways = find_closest_elements(point, [first, first, nearby, outside], "test")
        with tempfile.TemporaryDirectory() as folder:
            audit = Path(folder) / "duplicates.csv"
            label = create_location_label(point, ways, "test", str(audit))
            self.assertEqual(label["smoothness"], "good")
            self.assertIsNone(label["surface"])
            self.assertEqual(pd.read_csv(audit)["source_file"].tolist(), ["test"])

    def test_last_match_wins_across_payload_files(self):
        """Keep one row per coordinate and use the last matching file in filename order."""
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(None):
            root = Path(folder)
            output = root / "labels.parquet"
            for filename, surface in [("b.json", "asphalt"), ("a.json", "gravel")]:
                road = way(1, "primary", 51, surface=surface)
                payload = {"points": [[15, 51]], "elements": [road]}
                (root / filename).write_text(json.dumps(payload), encoding="utf-8")

            build_location_labels(folder, str(output), str(root / "duplicates.csv"))
            self.assertEqual(pd.read_parquet(output)["surface"].tolist(), ["asphalt"])


class ScenarioTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.mapped = cls.root / "labels"
        locations = pd.DataFrame([
            (51, 15, "intermediate", "asphalt"),
            (51, 15, "intermediate", "asphalt"),
            (52, 15, "bad", None),
            (53, 15, "unknown", "concrete"),
            (54, 15, None, None),
            (55, 15, "good", "asphalt"),
        ], columns=["lat", "lon", "smoothness", "surface"])
        locations.to_parquet(cls.root / "locations.parquet")
        with redirect_stdout(None):
            build_mapped_labels(cls.root / "locations.parquet", cls.mapped)

    def labels(self, scenario, lat=51):
        df = pd.read_parquet(self.mapped / f"osm_labels_{scenario}.parquet")
        return sorted(df.loc[df.lat == lat, "label"].tolist())

    def test_all_scenarios_map_the_same_road_to_the_expected_labels(self):
        """Check all 24 outputs for intermediate asphalt, including duplicate and alternative labels."""
        # Each row lists c1 (smoothness), c2 (surface), c3 (means) and c4 (distinct alternatives).
        expected = {
            "sm1_surf1": ([1.0], [0.3], [0.65], [0.3, 1.0]),
            "sm1_surf2": ([1.0], [0.5], [0.75], [0.5, 1.0]),
            "sm1_surf3": ([1.0], [0.0, 1.0], [0.5, 1.0], [0.0, 1.0]),
            "sm2_surf1": ([1.5], [0.3], [0.9], [0.3, 1.5]),
            "sm2_surf2": ([1.5], [0.5], [1.0], [0.5, 1.5]),
            "sm2_surf3": ([1.5], [0.0, 1.0], [0.75, 1.25], [0.0, 1.0, 1.5]),
        }
        self.assertEqual(len(list(self.mapped.glob("*.parquet"))), 24)
        for mapping, combinations in expected.items():
            for number, labels in enumerate(combinations, start=1):
                scenario = f"{mapping}_c{number}"
                with self.subTest(scenario=scenario):
                    self.assertEqual(self.labels(scenario), labels)

    def test_missing_or_unknown_tags_fall_back_to_the_available_score(self):
        """Keep a usable tag even when its score is zero and drop roads with neither tag."""
        for strategy in ("c1", "c2", "c3", "c4"):
            with self.subTest(strategy=strategy):
                scenario = f"sm1_surf1_{strategy}"
                self.assertEqual(self.labels(scenario, 52), [2.0])
                self.assertEqual(self.labels(scenario, 53), [1.2])
                self.assertEqual(self.labels(scenario, 54), [])

        self.assertEqual(self.labels("sm1_surf1_c1", 55), [0.0])
        self.assertEqual(self.labels("sm1_surf3_c4", 55), [0.0, 1.0])

    def test_join_keeps_alternatives_only_for_matched_moving_cars(self):
        """Preserve both candidate labels through the join while filtering ineligible readings."""
        raw, output = self.root / "raw", self.root / "joined"
        raw.mkdir()
        rows = [(51, 15, "Car", 4), (51, 15, "Car", 3), (51, 15, "Bike", 8), (51, 16, "Car", 10)]
        pd.DataFrame(rows, columns=["lat", "lon", "vehicleType", "speed"]).to_csv(raw / "input.csv", index=False)
        with redirect_stdout(None):
            join_labels_to_streets(self.mapped, raw, output)
        joined = pd.read_parquet(output / "osm_dataset_sm1_surf3_c2.parquet")
        self.assertCountEqual(list(zip(joined.speed, joined.label)), [(4, 0.0), (4, 1.0)])
