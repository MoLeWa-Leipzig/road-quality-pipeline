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

"""Synthetic CSV-to-model runs, optimisation and feature cache checks."""

import logging
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.ds_building.manual_labels.run_manual_ds_build import ManualLabelsConfig, run_pipeline
from src.experiments import run_all_optimisations as runner
from src.experiments.hp_optimisation import pipeline as optimisation
from src.experiments.hp_optimisation.ridge import run_ridge_optimisation
from src.model_building.config.experiment_config import ExperimentConfig
from src.model_building.config.model_config import LinearModelConfig
from src.model_building.data.data_loader import DataConfig, load_feature_ds
from src.model_building.model_evaluation_pipeline import run_experiment


def _write_survey(root: Path) -> ManualLabelsConfig:
    """Assign each rating one reading more than 5 m away from its neighbours."""
    classes = np.arange(30) % 3
    points = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=30, freq="s"),
        "lat": 51 + np.arange(30) * 0.0001, "lon": 15.0,
    })
    labels = points.assign(label=np.array(["good", "medium", "bad"])[classes])
    readings = points.assign(vehicleType="Car", vibration_x=0.0, vibration_y=0.0,
                             vibration_z=10.0 + 2 * classes, speed=25.0)
    raw = root / "raw"
    raw.mkdir()
    labels.to_csv(root / "labels.csv", index=False)
    readings.iloc[:15].to_csv(raw / "first.csv", index=False)
    readings.iloc[15:].to_csv(raw / "second.csv", index=False)
    return ManualLabelsConfig(str(root / "labels.csv"), str(raw), str(root / "manual"))


def _ridge_experiment() -> ExperimentConfig:
    return ExperimentConfig(
        experiment_name="synthetic", case_type="A", all_osm_data=None, cross_validation_k=2,
        ds_version="test", feature_set_name="magnitude", features=["vibration_magnitude"],
        model="Linear", linear_model_config=LinearModelConfig(alpha=1), test_set_percentage=0.3,
    )


def _write_labelled_inputs(root: Path) -> None:
    """One manual and one OSM dataset with speeds below, at and above the threshold."""
    rows = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=3, freq="s"), "lat": 51.0, "lon": 15.0,
        "vibration_x": 0.0, "vibration_y": 0.0, "vibration_z": 11.0, "speed": [2.0, 3.0, 4.0],
    })
    # A decimal radius is part of the dataset ID and must survive the cache round trip.
    for source, key, target in [
        ("manual", "radius5.5_mappingproceduresingle", "bad"),
        ("osm", "sm1_surf1_c1", 1.5),
    ]:
        folder = root / source
        folder.mkdir()
        rows.assign(label=target).to_parquet(folder / f"{source}_dataset_{key}.parquet")


class PipelineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = DataConfig(
            osm_ds_dir=str(self.root / "osm"),
            manual_ds_dir=str(self.root / "manual"),
            feature_ds_dir=str(self.root / "cache"),
            skip_feature_build_if_exists=False,
        )

    def test_manual_csv_to_evaluated_ridge(self):
        """Recover a known signal through CSV loading, matching, Parquet, features and Ridge fitting."""
        survey = _write_survey(self.root)
        experiment = _ridge_experiment()
        with redirect_stdout(None):
            path = run_pipeline(survey)
            result, = run_experiment(self.data, experiment, logger=logging.getLogger(__name__)).values()

        self.assertEqual(len(pd.read_parquet(path + ".parquet")), 30)
        self.assertEqual(list(result.median_data_set.test_x), ["vibration_magnitude"])
        self.assertEqual(len(result.median_data_set.manual_train_y), 21)
        mean, _ = result.get_final_performance()
        self.assertEqual(mean.inference_n_samples, 18)
        # The synthetic target is linear in the vibration magnitude.
        self.assertEqual(mean.f1_macro, 1.0)
        self.assertLess(mean.mae, 0.05)

    def test_tracking_keeps_one_trial_per_dataset_across_splits(self):
        """Report both splits together for each mapping and return the matching result."""
        survey = _write_survey(self.root)
        experiment = _ridge_experiment()
        tracker = Mock(spec=["start_trial", "end_trial"])
        with redirect_stdout(None):
            run_pipeline(survey)
            run_pipeline(replace(survey, mapping_procedure="single"))
            results = run_experiment(
                self.data, experiment, logger=logging.getLogger(__name__),
                mlflow_logger=tracker, parameter_set_id=0,
            )

        self.assertEqual(len(results), 2)
        events = [name for name, _, _ in tracker.method_calls]
        self.assertEqual(events, ["start_trial", "end_trial"] * 2)
        for start, end in zip(tracker.start_trial.call_args_list, tracker.end_trial.call_args_list):
            case, config, parameter_id = start.args
            self.assertEqual(config, experiment)
            self.assertEqual(parameter_id, 0)
            result = results[case.case_id]
            self.assertIs(end.args[0], result)
            self.assertEqual(result.median_data_set.test_case_id, case.case_id)
            mean, _ = result.get_final_performance()
            self.assertEqual(mean.inference_n_samples, 18)

    def test_ridge_search_keeps_each_mapping_and_parameter_pair(self):
        """Track both mappings and both Ridge settings under a single parent run."""
        survey = _write_survey(self.root)
        with redirect_stdout(None):
            run_pipeline(survey)
            run_pipeline(replace(survey, mapping_procedure="single"))

        with (
            patch.object(optimisation, "setup_data_config", return_value=self.data),
            patch.object(optimisation, "configure_pipeline_logging"),
            patch.object(optimisation, "CROSS_VALIDATION_K", 2),
            patch.object(optimisation, "_start_parent_run") as start_parent,
            redirect_stdout(None),
        ):
            results = run_ridge_optimisation("A", None, n_parameter_sets=2, log_to_mlflow=True)

        start_parent.assert_called_once()
        start_parent.return_value.end_parent_run.assert_called_once()
        case_ids = {result.testcase_id for result in results}
        self.assertEqual(len(case_ids), 2)
        self.assertEqual(len(results), 4)
        for case_id in case_ids:
            parameter_ids = [result.parameter_set_id for result in results if result.testcase_id == case_id]
            self.assertCountEqual(parameter_ids, [0, 1])

    def test_cached_and_rebuilt_features_agree_for_both_sources(self):
        """Preserve dataset IDs, filtered readings and targets when loading both sources from cache."""
        _write_labelled_inputs(self.root)
        # Missing source folders force the second read to use the cache.
        cached = replace(self.data, manual_ds_dir=str(self.root / "missing_manual"),
                         osm_ds_dir=str(self.root / "missing_osm"), skip_feature_build_if_exists=True)
        with redirect_stdout(None):
            original = load_feature_ds(self.data)
            restored = load_feature_ds(cached)

        for source, expected_label in [("manual", 2.0), ("osm", 1.5)]:
            with self.subTest(source=source):
                self.assertEqual(original[source].keys(), restored[source].keys())
                key, = original[source]
                df = restored[source][key]
                pd.testing.assert_frame_equal(original[source][key], df)
                self.assertEqual(df.label.tolist(), [expected_label])
                self.assertEqual(df.speed.tolist(), [4.0])
                self.assertEqual(df.latitude.tolist(), [51.0])
                self.assertEqual(df.longitude.tolist(), [15.0])


class RayWorkerTest(unittest.TestCase):
    def test_missing_ray_address_reports_the_required_setting(self):
        """Explain how to configure Ray before attempting a cluster connection."""
        with patch.dict(os.environ, clear=True):
            with self.assertRaisesRegex(RuntimeError, "RAY_ADDRESS"):
                runner.run_all_optimisations_on_ray()

    def test_tracking_requires_a_non_blank_uri(self):
        """Reject missing or blank tracking settings before sending them to a worker."""
        for settings in ({}, {"MLFLOW_TRACKING_URI": "   "}):
            with self.subTest(settings=settings), patch.dict(os.environ, settings, clear=True):
                with self.assertRaisesRegex(RuntimeError, "MLFLOW_TRACKING_URI"):
                    optimisation.get_mlflow_tracking_uri()

    def test_disabled_tracking_omits_mlflow_settings(self):
        """Avoid reading or forwarding the tracking URI when logging is disabled."""
        with (
            patch.object(runner, "LOG_TO_MLFLOW", False),
            patch.object(runner, "get_mlflow_tracking_uri") as get_uri,
        ):
            environment = runner._ray_runtime_env()

        get_uri.assert_not_called()
        self.assertNotIn("MLFLOW_TRACKING_URI", environment["env_vars"])

    def test_ray_requires_both_feature_sources(self):
        """Reject an empty or one-sided cache before the worker can run zero trials."""
        for available, missing in [(None, "manual"), ("manual", "osm"), ("osm", "manual")]:
            with self.subTest(available=available), tempfile.TemporaryDirectory() as tmp:
                cache = Path(tmp)
                if available:
                    (cache / available).mkdir()
                    (cache / available / "features.parquet").write_bytes(b"data")

                with self.assertRaisesRegex(FileNotFoundError, missing):
                    runner._read_feature_files(cache)

    def test_ray_cannot_rebuild_features_on_the_worker(self):
        """Prevent a remote rebuild when only the cached tables are available."""
        with (
            patch.dict(os.environ, {"RAY_ADDRESS": "test"}),
            patch.object(runner, "SKIP_FEATURE_BUILD_IF_EXISTS", False),
        ):
            with self.assertRaisesRegex(RuntimeError, "SKIP_FEATURE_BUILD_IF_EXISTS"):
                runner.run_all_optimisations_on_ray()

    def test_worker_restores_directory_after_failed_search(self):
        """Keep both feature sources separate and restore the working directory on failure."""
        original_dir = Path.cwd()
        files = {"manual/features.parquet": b"manual", "osm/features.parquet": b"osm"}

        def failing_search():
            self.assertNotEqual(Path.cwd(), original_dir)
            self.assertEqual(runner._read_feature_files(Path(runner.FEATURE_DS_DIR)), files)
            raise RuntimeError("Training failed")

        with patch.object(runner, "run_all_optimisations", failing_search):
            with self.assertRaisesRegex(RuntimeError, "Training failed"):
                runner._run_with_feature_files(files)
        self.assertEqual(Path.cwd(), original_dir)
