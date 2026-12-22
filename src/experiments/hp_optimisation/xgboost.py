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

from src.experiments.experiment_config_defaults import LOG_TO_MLFLOW, XGB_N_PARAMETER_SETS
from src.experiments.hp_optimisation.parameter_sampling import sample_parameter_combinations
from src.experiments.hp_optimisation.pipeline import ModelParameterRun, run_model_optimisation
from src.experiments.hp_optimisation.result import OptimisationResult
from src.model_building.config.model_config import XGBoostModelConfig


def run_xgb_optimisation(
    test_case: str,
    use_all_osm: bool | None,
    n_parameter_sets: int = XGB_N_PARAMETER_SETS,
    log_to_mlflow: bool = LOG_TO_MLFLOW,
) -> list[OptimisationResult]:
    """Run randomised XGBoost hyperparameter optimisation across configured datasets."""
    parameter_space = {
        "n_estimators": [100, 200, 400, 800],
        "learning_rate": [0.03, 0.05, 0.1, 0.2],
        "max_depth": [3, 4, 5, 6, 8],
        "min_child_weight": [1, 3, 5, 10, 20],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
        "reg_lambda": [0.5, 1.0, 5.0, 10.0],
    }
    sampled_parameters = sample_parameter_combinations(parameter_space, n_parameter_sets)
    parameter_runs = [
        ModelParameterRun(
            parameter_set_id=parameter_set_id,
            parameters=parameters,
            model_config=XGBoostModelConfig(**parameters),
        )
        for parameter_set_id, parameters in enumerate(sampled_parameters)
    ]

    return run_model_optimisation(
        model_name="XGBoost",
        test_case=test_case,
        use_all_osm=use_all_osm,
        parameter_runs=parameter_runs,
        log_to_mlflow=log_to_mlflow,
    )


if __name__ == "__main__":
    run_xgb_optimisation("A", None)
    run_xgb_optimisation("B", True)
    run_xgb_optimisation("B", False)
    run_xgb_optimisation("C", True)
    run_xgb_optimisation("C", False)
