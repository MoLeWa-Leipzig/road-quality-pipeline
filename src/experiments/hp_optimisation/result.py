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

from dataclasses import dataclass

from src.model_building.models.metrics import ModelPerformance, ModelPerformanceStd

ParameterValue = int | float | str
ParameterSet = dict[str, ParameterValue]


@dataclass(frozen=True)
class OptimisationResult:
    """Final cross-validation result for one model parameter set and one dataset test case."""

    model_name: str
    parameter_set_id: int
    parameters: ParameterSet
    testcase_id: str
    performance: ModelPerformance
    performance_std: ModelPerformanceStd
