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

"""Set up, train and evaluate road-quality regressors on one data split."""

import time
from dataclasses import asdict

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.model_building.config.experiment_config import ExperimentConfig
from src.model_building.config.model_config import ANNModelConfig, LinearModelConfig, XGBoostModelConfig
from src.model_building.data.data_split import split_model_data_for_validation
from src.model_building.data.model_data import ModelData
from src.model_building.features.features import label_discrete_from_continuous
from src.model_building.models.metrics import ModelPerformance
from src.model_building.models.models_ann import TwoPhaseANNModel

Model = TwoPhaseANNModel | Pipeline | XGBRegressor


def setup_model(experiment_config: ExperimentConfig) -> Model:
    """Create a fresh regressor for each split using the selected hyperparameters."""
    model_params = experiment_config.get_model_params()

    if experiment_config.model == "ANN":
        if not isinstance(model_params, ANNModelConfig):
            raise ValueError(f"ANN selected, but got {type(model_params).__name__}.")
        ann_config = asdict(model_params)
        # The validation fraction controls the split, not the network architecture.
        ann_config.pop("val_set_percentage")
        return TwoPhaseANNModel(**ann_config)

    if experiment_config.model == "Linear":
        if not isinstance(model_params, LinearModelConfig):
            raise ValueError(f"Linear selected, but got {type(model_params).__name__}.")
        # Fitting the pipeline learns the scaling parameters from the training rows only.
        return make_pipeline(
            StandardScaler(),
            Ridge(**asdict(model_params)),
        )

    if experiment_config.model == "XGBoost":
        if not isinstance(model_params, XGBoostModelConfig):
            raise ValueError(f"XGBoost selected, but got {type(model_params).__name__}.")
        return XGBRegressor(**asdict(model_params))

    raise ValueError(f"Unknown model: {experiment_config.model}")


def update_model_data_for_validation(
    model: Model,
    model_data: ModelData,
    experiment_config: ExperimentConfig,
) -> ModelData:
    """Only the ANN reserves validation readings from the training set."""
    if isinstance(model, TwoPhaseANNModel):
        model_params = experiment_config.get_model_params()
        if not isinstance(model_params, ANNModelConfig):
            raise ValueError(f"ANN validation split requested, but got {type(model_params).__name__}.")
        return split_model_data_for_validation(model_data, model_params)

    if isinstance(model, (Pipeline, XGBRegressor)):
        return model_data

    raise ValueError(f"Unknown model: {type(model)}")


def train_model(model: Model, model_data: ModelData) -> Model:
    """Fit Ridge and XGBoost on pooled readings. The ANN uses each source separately."""
    if isinstance(model, TwoPhaseANNModel):
        return model.fit(model_data)

    if isinstance(model, (Pipeline, XGBRegressor)):
        train_x, train_y = model_data.get_train_xy()
        return model.fit(train_x, train_y)

    raise ValueError(f"Unknown model: {type(model)}")


def _calc_f1_scores(test_y: pd.Series, predictions: pd.Series) -> tuple[float, float, float, float]:
    """Include all three classes in macro F1, even when a class is absent."""
    class_scores = f1_score(
        label_discrete_from_continuous(test_y),
        label_discrete_from_continuous(predictions),
        labels=[0, 1, 2],
        average=None,
        zero_division=0,
    )
    f1_good, f1_medium, f1_bad = class_scores
    return class_scores.mean(), f1_good, f1_medium, f1_bad


def evaluate_model(
    model: Model,
    model_data: ModelData,
) -> tuple[Model, ModelPerformance]:
    """Train a model, score it on the held-out manual test set, and return both.

    Training time is measured around `train_model`. Inference time is measured
    around `trained_model.predict(model_data.test_x)` and reported as milliseconds per
    test sample, together with the number of samples timed.

    MAE is calculated on the numeric label scale. F1 metrics are calculated
    after converting both true labels and predictions to the discrete road
    quality classes: 0=good, 1=medium, and 2=bad.
    """
    train_start = time.perf_counter()
    trained_model = train_model(model, model_data)
    train_time_s = time.perf_counter() - train_start

    inference_start = time.perf_counter()
    raw_predictions = trained_model.predict(model_data.test_x)
    inference_time_s = time.perf_counter() - inference_start

    inference_n_samples = len(model_data.test_x.index)
    inference_time_ms_per_sample = (inference_time_s * 1000) / inference_n_samples

    predictions = pd.Series(raw_predictions, index=model_data.test_y.index)
    score_mae = mean_absolute_error(model_data.test_y, predictions)
    f1_macro, f1_good, f1_medium, f1_bad = _calc_f1_scores(model_data.test_y, predictions)

    performance = ModelPerformance(
        mae=score_mae,
        f1_macro=f1_macro,
        f1_good=f1_good,
        f1_medium=f1_medium,
        f1_bad=f1_bad,
        train_time_s=train_time_s,
        inference_time_ms_per_sample=inference_time_ms_per_sample,
        inference_n_samples=inference_n_samples,
    )

    return trained_model, performance
