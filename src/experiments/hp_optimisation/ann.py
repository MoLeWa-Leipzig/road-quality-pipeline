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

from src.experiments.experiment_config_defaults import ANN_N_PARAMETER_SETS, LOG_TO_MLFLOW
from src.experiments.hp_optimisation.parameter_sampling import sample_parameter_combinations
from src.experiments.hp_optimisation.pipeline import ModelParameterRun, run_model_optimisation
from src.experiments.hp_optimisation.result import OptimisationResult
from src.model_building.config.model_config import ANNModelConfig


def run_ann_optimisation(
    test_case: str,
    use_all_osm: bool | None,
    n_parameter_sets: int = ANN_N_PARAMETER_SETS,
    log_to_mlflow: bool = LOG_TO_MLFLOW,
) -> list[OptimisationResult]:
    """Run randomised ANN hyperparameter optimisation across configured datasets."""
    # The validation fraction stays fixed across all sampled networks.
    val_set_percentage = 0.2
    parameter_space = {
        "layer_num_first_round": [2, 4, 6, 8, 10],
        "layer_num_second_round": [1, 2, 3, 4],
        "pretrain_learning_rate": [0.0001, 0.0005, 0.001, 0.005],
        "finetune_learning_rate": [0.0001, 0.0005, 0.001, 0.005],
        "batch_size": [32, 64, 128],
        "dropout": [0.0, 0.1, 0.2, 0.3],
        "weight_decay": [0.0, 0.00001, 0.0001, 0.001],
    }
    sampled_parameters = sample_parameter_combinations(parameter_space, n_parameter_sets)
    parameter_runs = [
        ModelParameterRun(
            parameter_set_id=parameter_set_id,
            parameters=parameters,
            model_config=ANNModelConfig(val_set_percentage=val_set_percentage, **parameters),
        )
        for parameter_set_id, parameters in enumerate(sampled_parameters)
    ]

    return run_model_optimisation(
        model_name="ANN",
        test_case=test_case,
        use_all_osm=use_all_osm,
        parameter_runs=parameter_runs,
        log_to_mlflow=log_to_mlflow,
    )


if __name__ == "__main__":
    run_ann_optimisation("A", None)
    run_ann_optimisation("B", True)
    run_ann_optimisation("B", False)
    run_ann_optimisation("C", True)
    run_ann_optimisation("C", False)
