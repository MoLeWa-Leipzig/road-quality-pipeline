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

from dataclasses import asdict
import logging
import sys

from src.model_building.data.data_test_cases import DataTestCase
from src.model_building.data.model_data import ModelData
from src.model_building.models.metrics import CrossValidationPerformance

LOGGER_NAME = "model_building.pipeline"


def configure_pipeline_logging() -> logging.Logger:
    """Configure a lightweight stdout logger for pipeline events."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)

    logger.propagate = False
    return logger


def log_testcase_started(logger: logging.Logger, test_case: DataTestCase) -> None:
    """Log the raw data size for a testcase once before model-specific processing."""
    manual_size = 0 if test_case.manual_ds is None else len(test_case.manual_ds.index)
    osm_size = 0 if test_case.osm_ds is None else len(test_case.osm_ds.index)

    logger.info(
        "event=testcase_started testcase_id=%s manual_rows=%s osm_rows=%s",
        test_case.case_id,
        manual_size,
        osm_size,
    )


def log_model_data_used(logger: logging.Logger, testcase_id: str, model_name: str, model_data: ModelData) -> None:
    """Log the data rows available to a model after model-specific data preparation."""
    logger.info(
        (
            "event=model_data_used testcase_id=%s model=%s "
            "case_origin=%s random_state=%s "
            "manual_train_rows=%s osm_train_rows=%s manual_val_rows=%s osm_val_rows=%s test_rows=%s"
        ),
        testcase_id,
        model_name,
        model_data.test_case_id,
        model_data.random_state,
        len(model_data.manual_train_y.index),
        len(model_data.osm_train_y.index),
        len(model_data.manual_val_y.index),
        len(model_data.osm_val_y.index),
        len(model_data.test_y.index),
    )


def log_model_metrics(logger: logging.Logger, testcase_id: str, model_name: str, metrics: dict[str, float]) -> None:
    """Log evaluation metrics for one model and testcase."""
    logger.info(
        "event=model_evaluated testcase_id=%s model=%s metrics=%s",
        testcase_id,
        model_name,
        metrics,
    )


def log_cross_val_performance(
    logger: logging.Logger,
    testcase_id: str,
    model_name: str,
    cross_val_performance: CrossValidationPerformance,
) -> None:
    """Log the final averaged performance across repeated stratified splits."""
    performance, performance_std = cross_val_performance.get_final_performance()
    logger.info(
        "event=cross_val_performance testcase_id=%s model=%s metrics=%s metrics_std=%s",
        testcase_id,
        model_name,
        asdict(performance),
        asdict(performance_std),
    )
