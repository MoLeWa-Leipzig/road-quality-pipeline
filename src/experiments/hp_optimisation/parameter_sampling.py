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

from itertools import product

import numpy as np

from src.experiments.hp_optimisation.result import ParameterSet, ParameterValue


def sample_parameter_combinations(
    parameter_space: dict[str, list[ParameterValue]],
    n_combinations: int,
    random_state: int = 42,
) -> list[ParameterSet]:
    """Sample without replacement, keeping the draw order for parameter set IDs."""
    # Keep the grid in its original order so the same seed selects the same values.
    parameter_names = list(parameter_space.keys())
    candidate_values = parameter_space.values()
    combinations = list(product(*candidate_values))
    available = len(combinations)

    if n_combinations > available:
        raise ValueError(
            f"Requested {n_combinations} parameter combinations, but only "
            f"{available} unique combinations exist."
        )

    rng = np.random.default_rng(random_state)
    selected_indices = rng.choice(available, size=n_combinations, replace=False)

    return [
        dict(zip(parameter_names, combinations[index]))
        for index in selected_indices
    ]
