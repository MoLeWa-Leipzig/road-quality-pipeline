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

"""Model fitting, scoring and the selection of a representative split."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

from src.model_building.config.experiment_config import ExperimentConfig
from src.model_building.config.model_config import ANNModelConfig, LinearModelConfig, XGBoostModelConfig
from src.model_building.data.model_data import ModelData
from src.model_building.models.metrics import CrossValidationPerformance, ModelPerformance
from src.model_building.models.model_build import evaluate_model, setup_model


def _example_data() -> ModelData:
    return ModelData(
        test_case_id="example", random_state=0,
        manual_train_x=pd.DataFrame({"speed": [5.0, 10.0, 15.0]}), manual_train_y=pd.Series([0.0, 1.0, 2.0]),
        osm_train_x=pd.DataFrame(), osm_train_y=pd.Series(dtype=float),
        test_x=pd.DataFrame({"speed": [20.0, 30.0, 40.0]}), test_y=pd.Series([0.0, 1.0, 2.0]),
    )


def _combined_experiment(model: str) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_name="test", case_type="B", all_osm_data=False, cross_validation_k=1,
        ds_version="test", feature_set_name="speed", features=["speed"], model=model,
        test_set_percentage=0.3,
    )


def _split_scores(f1: float, mae: float) -> ModelPerformance:
    return ModelPerformance(
        mae=mae, f1_macro=f1, f1_good=f1, f1_medium=f1, f1_bad=f1,
        train_time_s=1, inference_time_ms_per_sample=1, inference_n_samples=30,
    )


class EvaluationTest(unittest.TestCase):
    def test_mae_uses_raw_values_and_f1_uses_thresholded_predictions(self):
        """Measure MAE on continuous predictions and apply the F1 thresholds before rounding."""
        model = make_pipeline(Ridge())
        # 0.4996 belongs to class 0 even though the map export rounds it to 0.5.
        with patch.object(model, "predict", return_value=np.array([0.4996, 1.5, 1.75])):
            _, scores = evaluate_model(model, _example_data())
        self.assertAlmostEqual(scores.mae, (0.4996 + 0.5 + 0.25) / 3)
        self.assertEqual(scores.f1_good, 1)
        self.assertEqual(scores.f1_medium, 0)
        self.assertAlmostEqual(scores.f1_bad, 2 / 3)
        self.assertAlmostEqual(scores.f1_macro, 5 / 9)
        self.assertEqual(scores.inference_n_samples, 3)

    def test_missing_class_still_contributes_zero_to_macro_f1(self):
        """Keep the three-class denominator when a split contains no examples of one class."""
        model = make_pipeline(Ridge())
        data = replace(_example_data(), test_y=pd.Series([0.0, 0.0, 1.0]))
        with patch.object(model, "predict", return_value=data.test_y):
            _, scores = evaluate_model(model, data)
        self.assertEqual(scores.f1_bad, 0)
        self.assertAlmostEqual(scores.f1_macro, 2 / 3)

    def test_ridge_standardises_using_only_the_combined_training_data(self):
        """Fit the scaler on both training sources so held-out speeds cannot affect scaling."""
        data = replace(_example_data(), osm_train_x=pd.DataFrame({"speed": [50.0]}), osm_train_y=pd.Series([1.0]))
        config = _combined_experiment("Linear").set_model_config(LinearModelConfig(alpha=1.0))
        fitted, _ = evaluate_model(setup_model(config), data)
        self.assertEqual(fitted[0].mean_[0], 20.0)

    def test_xgboost_learns_continuous_targets_from_both_training_sources(self):
        """A single tree should recover the distinct scores of two separated speed ranges."""
        data = replace(
            _example_data(),
            manual_train_y=pd.Series([0.25, 0.25, 0.25]),
            osm_train_x=pd.DataFrame({"speed": [25.0, 30.0, 35.0]}),
            osm_train_y=pd.Series([1.75, 1.75, 1.75]),
            test_x=pd.DataFrame({"speed": [7.0, 28.0, 32.0]}),
            test_y=pd.Series([0.25, 1.75, 1.75]),
        )
        params = XGBoostModelConfig(
            device="cpu", n_estimators=1, max_depth=1, learning_rate=1.0, reg_lambda=0.0
        )
        config = _combined_experiment("XGBoost").set_model_config(params)
        fitted, _ = evaluate_model(setup_model(config), data)
        np.testing.assert_allclose(fitted.predict(data.test_x), data.test_y)

    def test_ann_pretrains_on_osm_then_fits_manual_head_with_frozen_backbone(self):
        """Preserve OSM scaling and learned features when fitting the new head on manual ratings."""
        network = ANNModelConfig(
            val_set_percentage=0.2, layer_num_first_round=1, layer_num_second_round=1,
            device="cpu", pretrain_max_epochs=1, finetune_max_epochs=1,
        )
        config = _combined_experiment("ANN").set_model_config(network)
        data = replace(
            _example_data(),
            osm_train_x=pd.DataFrame({"speed": [40.0, 50.0]}), osm_train_y=pd.Series([0.3, 1.5]),
            osm_val_x=pd.DataFrame({"speed": [55.0]}), osm_val_y=pd.Series([0.3]),
            manual_val_x=pd.DataFrame({"speed": [9.0]}), manual_val_y=pd.Series([1.0]),
        )
        fitted, scores = evaluate_model(setup_model(config), data)
        self.assertEqual(fitted.scaler.mean_[0], 45.0)
        self.assertEqual((fitted.best_pretrain_epoch, fitted.best_finetune_epoch), (1, 1))
        self.assertIs(fitted.prediction_head, fitted.finetune_head)
        self.assertTrue(all(not p.requires_grad for p in fitted.backbone.parameters()))
        self.assertTrue(np.isfinite(scores.mae))

    def test_manual_ann_restores_best_weights_after_early_stopping(self):
        """Compare the restored model with a run that ended at the best epoch."""
        data = replace(
            _example_data(),
            manual_val_x=pd.DataFrame({"speed": [9.0]}),
            manual_val_y=pd.Series([1.0]),
        )
        config = replace(_combined_experiment("ANN"), case_type="A", all_osm_data=None)
        # Make the first epoch the only one that can clear the improvement threshold.
        network = ANNModelConfig(
            val_set_percentage=0.2, layer_num_first_round=1, layer_num_second_round=1,
            device="cpu", finetune_max_epochs=5, early_stopping_patience=2,
            early_stopping_min_delta=100.0,
        )
        one_epoch = replace(network, finetune_max_epochs=1)
        reference = setup_model(config.set_model_config(one_epoch)).fit(data)
        fitted = setup_model(config.set_model_config(network)).fit(data)

        self.assertTrue(all(p.requires_grad for p in fitted.backbone.parameters()))
        self.assertEqual(len(fitted.finetune_losses), 3)
        self.assertEqual(fitted.best_finetune_epoch, 1)
        np.testing.assert_array_equal(fitted.predict(data.test_x), reference.predict(data.test_x))


class PerformanceSummaryTest(unittest.TestCase):
    def test_split_scores_are_unweighted_but_prediction_time_is_per_sample(self):
        """Weight mean prediction time by sample count and measure variation across splits."""
        summary = CrossValidationPerformance()
        summary.add_performance(_split_scores(f1=0.8, mae=0.2))
        second = replace(
            _split_scores(f1=0.6, mae=0.4),
            f1_good=0.9, f1_medium=0.7, f1_bad=0.2,
            inference_time_ms_per_sample=3, inference_n_samples=10,
        )
        summary.add_performance(second)

        mean, std = summary.get_final_performance()
        self.assertAlmostEqual(mean.f1_macro, 0.7)
        self.assertAlmostEqual(std.f1_macro, 0.1)
        self.assertAlmostEqual(mean.f1_good, 0.85)
        self.assertAlmostEqual(mean.f1_medium, 0.75)
        self.assertAlmostEqual(mean.f1_bad, 0.5)
        self.assertAlmostEqual(mean.mae, 0.3)
        self.assertEqual(mean.inference_n_samples, 40)
        self.assertEqual(mean.inference_time_ms_per_sample, 1.5)
        self.assertEqual(std.inference_time_ms_per_sample, 1.0)
        self.assertEqual(std.inference_n_samples, 10)

    def test_upper_median_breaks_f1_ties_by_mae_and_preserves_model_data_pair(self):
        """Keep the selected model paired with its own test data when two middle F1 scores tie."""
        summary = CrossValidationPerformance()
        models = [make_pipeline(Ridge()) for _ in range(4)]
        for i, (f1, mae) in enumerate([(0.6, 0.2), (0.9, 0.1), (0.3, 0.9), (0.6, 0.5)]):
            summary.add_model(models[i])
            summary.add_model_data(replace(_example_data(), random_state=i))
            summary.add_performance(_split_scores(f1, mae))

        summary.calculate_median_model()
        self.assertIs(summary.median_model, models[0])
        self.assertEqual(summary.median_data_set.random_state, 0)
        self.assertEqual(summary.median_performance.mae, 0.2)

    def test_incomplete_records_cannot_be_ranked(self):
        """Reject a summary that could associate scores with a missing model or dataset."""
        summary = CrossValidationPerformance()
        summary.add_performance(_split_scores(f1=0.8, mae=0.2))
        with self.assertRaises(ValueError):
            summary.calculate_median_model()
