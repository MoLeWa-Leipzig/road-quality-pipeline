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

"""Check dataset combinations and the metadata used to identify experiment runs."""

import unittest

import pandas as pd

from src.model_building.config.experiment_config import ExperimentConfig
from src.model_building.data.data_test_cases import get_test_dataset_configurations


def _config(case_type: str) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_name="test",
        case_type=case_type,
        all_osm_data=None if case_type == "A" else False,
        cross_validation_k=1,
        ds_version="test",
        feature_set_name="speed",
        features=["speed"],
        model="Linear",
        test_set_percentage=0.3,
    )


class DatasetCaseTest(unittest.TestCase):
    def test_manual_case_preserves_decimal_radius_and_following_parameters(self):
        """Keep the full survey settings in experiment metadata even when the radius contains a dot."""
        dataset_id = "radius5.5_mappingproceduresingle_timewindow60s_vehicletypeCar"
        datasets = {"manual": {dataset_id: pd.DataFrame()}}
        case, = get_test_dataset_configurations(datasets, _config("A"))

        self.assertEqual(case.case_id, f"case_a__osm_no_points__{dataset_id}__None")
        self.assertIsNone(case.osm_ds)
        self.assertIsNone(case.osm_ds_id)
        params = case.manual_parameters
        self.assertEqual(params.manual_radius, "5.5")
        self.assertEqual(params.manual_mapping_procedure, "single")
        self.assertEqual(params.manual_time_window, "60s")
        self.assertEqual(params.manual_vehicle_type, "Car")

    def test_mixed_and_osm_cases_cover_each_pair_in_experiment_order(self):
        """Pair each manual test set with each OSM mapping in the established run order."""
        m1, m2 = "mappingproceduresingle", "mappingprocedureaverage"
        o1, o2 = "sm1_surf1_c1", "sm2_surf3_c4"
        datasets = {
            "manual": {m1: pd.DataFrame(), m2: pd.DataFrame()},
            "osm": {o1: pd.DataFrame(), o2: pd.DataFrame()},
        }
        expected = {
            "B": [(m1, o1), (m1, o2), (m2, o1), (m2, o2)],
            "C": [(m1, o1), (m2, o1), (m1, o2), (m2, o2)],
        }
        for mode, pairs in expected.items():
            with self.subTest(mode=mode):
                cases = get_test_dataset_configurations(datasets, _config(mode))
                self.assertEqual([(case.manual_ds_id, case.osm_ds_id) for case in cases], pairs)
                params = cases[-1].osm_parameters
                self.assertEqual(params.osm_smoothness_mapping, "2")
                self.assertEqual(params.osm_surface_mapping, "3")
                self.assertEqual(params.osm_combination_mapping, "4")
