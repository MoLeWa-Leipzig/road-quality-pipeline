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

"""Road-quality labels from the winning model."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from xgboost import XGBRegressor

from src.model_building.features.features import add_scores, label_discrete_from_continuous


def load_winner_model(model_dir: Path) -> XGBRegressor:
    """The fitted regressor of the logged MLflow model package in ``model_dir``."""
    model = XGBRegressor()
    model.load_model(model_dir / "model.ubj")
    model.set_params(device="cpu")   # trained on a GPU; prediction on CPU gives the same trees
    return model


def winner_run_id(model_dir: Path) -> str:
    """MLflow run id of the trial the model package belongs to."""
    reproducibility = json.loads((model_dir / "extra_files" / "reproducibility.json").read_text())
    return reproducibility["best_trial_run_id"]


def add_labels(readings: pd.DataFrame, model: XGBRegressor, decimals: int) -> pd.DataFrame:
    """Add the score features, the continuous prediction and the class 0/1/2 (good/medium/bad) derived from it.

    Features are passed in the order stored in the model, which XGBoost checks by name. The prediction
    is rounded to ``decimals`` before the class is derived, so a published value such as 0.5 never
    carries the class of 0.4997.
    """
    labelled = add_scores(readings)
    prediction = model.predict(labelled[model.get_booster().feature_names])
    labelled["label_continuous"] = prediction.astype(float).round(decimals)
    labelled["label_discrete"] = label_discrete_from_continuous(labelled["label_continuous"])
    return labelled
