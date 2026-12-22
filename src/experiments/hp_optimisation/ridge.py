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

import numpy as np

from src.experiments.experiment_config_defaults import LOG_TO_MLFLOW, RIDGE_N_PARAMETER_SETS
from src.experiments.hp_optimisation.pipeline import ModelParameterRun, run_model_optimisation
from src.experiments.hp_optimisation.result import OptimisationResult
from src.model_building.config.model_config import LinearModelConfig


def run_ridge_optimisation(
    test_case: str,
    use_all_osm: bool | None,
    n_parameter_sets: int = RIDGE_N_PARAMETER_SETS,
    log_to_mlflow: bool = LOG_TO_MLFLOW,
) -> list[OptimisationResult]:
    """Evaluate logarithmically spaced Ridge regularisation strengths."""
    alphas = np.logspace(-5, 5, n_parameter_sets).tolist()
    parameter_runs = [
        ModelParameterRun(
            parameter_set_id=parameter_set_id,
            parameters={"alpha": alpha},
            model_config=LinearModelConfig(alpha=alpha),
        )
        for parameter_set_id, alpha in enumerate(alphas)
    ]

    return run_model_optimisation(
        model_name="Linear",
        test_case=test_case,
        use_all_osm=use_all_osm,
        parameter_runs=parameter_runs,
        log_to_mlflow=log_to_mlflow,
    )


if __name__ == "__main__":
    run_ridge_optimisation("A", None)
    run_ridge_optimisation("B", True)
    run_ridge_optimisation("B", False)
    run_ridge_optimisation("C", True)
    run_ridge_optimisation("C", False)
