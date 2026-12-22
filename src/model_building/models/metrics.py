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

"""Summarise repeated splits and retain a representative fitted model."""

from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.model_building.data.model_data import ModelData
from src.model_building.models.models_ann import TwoPhaseANNModel

Model = Ridge | Pipeline | TwoPhaseANNModel | XGBRegressor


@dataclass(frozen=True)
class ModelPerformance:
    """Model quality and runtime metrics for one train/evaluation run."""

    mae: float
    f1_macro: float
    f1_good: float
    f1_medium: float
    f1_bad: float
    train_time_s: float
    inference_time_ms_per_sample: float
    inference_n_samples: int


@dataclass(frozen=True)
class ModelPerformanceStd:
    """Standard deviation of model quality and runtime metrics across CV splits."""

    mae: float
    f1_macro: float
    f1_good: float
    f1_medium: float
    f1_bad: float
    train_time_s: float
    inference_time_ms_per_sample: float
    inference_n_samples: float


@dataclass
class CrossValidationPerformance:
    """Collect and aggregate model performance across cross-validation splits."""

    median_model: Model | None = field(default=None)
    median_data_set: ModelData | None = field(default=None)
    median_performance: ModelPerformance | None = field(default=None)

    _performances: list[ModelPerformance] = field(default_factory=list)
    _models: list[Model] = field(default_factory=list)
    _used_data_sets: list[ModelData] = field(default_factory=list)

    def get_final_performance(self) -> tuple[ModelPerformance, ModelPerformanceStd]:
        """Give each split equal weight for quality, training time and standard deviations.

        Mean inference time is weighted by the number of predictions in each split.
        The sample count is the total across all splits.
        """
        mae = [run.mae for run in self._performances]
        f1_macro = [run.f1_macro for run in self._performances]
        f1_good = [run.f1_good for run in self._performances]
        f1_medium = [run.f1_medium for run in self._performances]
        f1_bad = [run.f1_bad for run in self._performances]
        train_times = [run.train_time_s for run in self._performances]
        inference_times = [run.inference_time_ms_per_sample for run in self._performances]
        sample_counts = [run.inference_n_samples for run in self._performances]

        performance = ModelPerformance(
            mae=float(np.mean(mae)),
            f1_macro=float(np.mean(f1_macro)),
            f1_good=float(np.mean(f1_good)),
            f1_medium=float(np.mean(f1_medium)),
            f1_bad=float(np.mean(f1_bad)),
            train_time_s=float(np.mean(train_times)),
            inference_time_ms_per_sample=float(np.average(inference_times, weights=sample_counts)),
            inference_n_samples=sum(sample_counts),
        )
        performance_std = ModelPerformanceStd(
            mae=float(np.std(mae)),
            f1_macro=float(np.std(f1_macro)),
            f1_good=float(np.std(f1_good)),
            f1_medium=float(np.std(f1_medium)),
            f1_bad=float(np.std(f1_bad)),
            train_time_s=float(np.std(train_times)),
            inference_time_ms_per_sample=float(np.std(inference_times)),
            inference_n_samples=float(np.std(sample_counts)),
        )
        return performance, performance_std

    def add_performance(self, performance: ModelPerformance) -> None:
        """Keep all metrics from one split together."""
        self._performances.append(performance)

    def add_model(self, model: Model) -> None:
        """Store the fitted model for one cross-validation split."""
        self._models.append(model)

    def add_model_data(self, model_data: ModelData) -> None:
        """Store the model data used for one cross-validation split."""
        self._used_data_sets.append(model_data)

    def calculate_median_model(self) -> "CrossValidationPerformance":
        """Cache the median fold's model, data, and metrics.

        Runs are ordered from worst to best by macro F1 first and MAE second.
        Higher macro F1 wins, with lower MAE breaking ties. For an even number
        of runs, the upper median is selected.
        """
        runs = self._performances
        if not runs:
            raise ValueError("Cannot calculate a median model without performance scores.")
        if len(self._models) != len(runs) or len(self._used_data_sets) != len(runs):
            raise ValueError(
                f"Cannot align cross-validation runs: {len(runs)} scores, "
                f"{len(self._models)} models, {len(self._used_data_sets)} datasets."
            )

        ranked_indices = sorted(
            range(len(runs)),
            key=lambda index: (runs[index].f1_macro, -runs[index].mae),
        )
        median_index = ranked_indices[len(ranked_indices) // 2]
        self.median_model = self._models[median_index]
        self.median_data_set = self._used_data_sets[median_index]
        self.median_performance = runs[median_index]

        # Keep all split scores for reporting, but release the other models and datasets.
        self._models.clear()
        self._used_data_sets.clear()
        return self
