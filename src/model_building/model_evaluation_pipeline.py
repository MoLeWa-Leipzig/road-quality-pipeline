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

"""Evaluate one model configuration across dataset combinations and repeated splits."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from src.model_building.config.experiment_config import ExperimentConfig
from src.model_building.config.model_config import ANNModelConfig
from src.model_building.data.data_loader import DataConfig, load_feature_ds
from src.model_building.data.data_split import build_stratified_shuffle_split_datasets
from src.model_building.data.data_test_cases import DataTestCase, get_test_dataset_configurations
from src.model_building.logging.pipeline_logging import (
    configure_pipeline_logging,
    log_cross_val_performance,
    log_testcase_started,
)
from src.model_building.models.metrics import CrossValidationPerformance
from src.model_building.models.model_build import (
    evaluate_model,
    setup_model,
    update_model_data_for_validation,
)

if TYPE_CHECKING:
    from src.model_building.logging.mlflow_logging import MlflowLogger


def run_experiment(
    data_config: DataConfig,
    experiment_config: ExperimentConfig,
    logger: logging.Logger | None = None,
    mlflow_logger: MlflowLogger | None = None,
    parameter_set_id: int | None = None,
) -> dict[str, CrossValidationPerformance]:
    """Return results by case ID for one set of model parameters.

    With MLflow tracking enabled, each dataset combination gets one trial
    covering all its splits.
    """
    if logger is None:
        logger = configure_pipeline_logging()

    features = load_feature_ds(data_config)
    test_cases = get_test_dataset_configurations(features, experiment_config)
    results = {}
    for test_case in test_cases:
        log_testcase_started(logger, test_case)
        if mlflow_logger is not None:
            if parameter_set_id is None:
                raise ValueError("parameter_set_id is required when mlflow_logger is provided.")
            mlflow_logger.start_trial(test_case, experiment_config, parameter_set_id)

        summary = crossvalidate_model(test_case, experiment_config, logger)
        results[test_case.case_id] = summary

        if mlflow_logger is not None:
            mlflow_logger.end_trial(summary)

    return results


def crossvalidate_model(
    test_case: DataTestCase,
    experiment_config: ExperimentConfig,
    logger: logging.Logger,
) -> CrossValidationPerformance:
    """Train a fresh model per split and retain the median model with its data."""
    splits = build_stratified_shuffle_split_datasets(test_case, experiment_config)
    summary = CrossValidationPerformance()

    for split in splits:
        model = setup_model(experiment_config)
        model_data = update_model_data_for_validation(model, split, experiment_config)
        trained_model, performance = evaluate_model(model, model_data)

        summary.add_performance(performance)
        summary.add_model(trained_model)
        summary.add_model_data(model_data)

    summary.calculate_median_model()
    log_cross_val_performance(logger, test_case.case_id, experiment_config.model, summary)
    return summary


def example() -> None:
    """Evaluate the ANN on manual ratings using the four raw sensor features."""
    data_config = DataConfig(
        osm_ds_dir="data/open_street_map/datasets",
        manual_ds_dir="data/molewa/datasets",
        feature_ds_dir="data/molewa/model_building/feature_ds",
        skip_feature_build_if_exists=True,
    )
    experiment_config = ExperimentConfig(
        experiment_name="Testrun",
        case_type="A",
        all_osm_data=None,
        cross_validation_k=10,
        ds_version="v1.0",
        feature_set_name="raw_features",
        features=["vibration_x", "vibration_y", "vibration_z", "speed"],
        model="ANN",
        test_set_percentage=0.3,
        ann_model_config=ANNModelConfig(
            val_set_percentage=0.2,
            layer_num_first_round=10,
            layer_num_second_round=3,
        ),
    )
    run_experiment(data_config, experiment_config)


if __name__ == "__main__":
    example()
