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

"""Shared data, evaluation and search settings for the optimisation scripts."""

EXPERIMENT_NAME = "road_quality_evaluation_1"
LOG_TO_MLFLOW = True
RUN_ON_RAY = True

OSM_DS_DIR = "data/open_street_map/datasets"
MANUAL_DS_DIR = "data/molewa/datasets"
FEATURE_DS_DIR = "data/molewa/model_building/feature_ds"
SKIP_FEATURE_BUILD_IF_EXISTS = True

DS_VERSION = "v2.0"
FEATURE_SET_NAME = "all_features"
FEATURES = [ "speed", "vibration_magnitude",
             "vibration_x", "vibration_y",
             "vibration_z", "score_mild",
             "score_standard", "score_strict"]

CROSS_VALIDATION_K = 10
TEST_SET_PERCENTAGE = 0.3

RIDGE_N_PARAMETER_SETS = 30
XGB_N_PARAMETER_SETS = 30
ANN_N_PARAMETER_SETS = 30
