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

"""OSM tag scores on the study scale from good (0) to bad (2).

The two smoothness and three surface mappings each use four combination
rules, yielding 24 label scenarios. Unlisted tags have no numeric score.
"""

# Prefer smoothness, prefer surface, average, or retain distinct alternatives.
COMBINATION_SCENARIOS = ("c1", "c2", "c3", "c4")

SMOOTHNESS_TO_LABEL_1 = {
    "excellent": 0.0,
    "good": 0.0,
    "intermediate": 1.0,
    "bad": 2.0,
    "very bad": 2.0,
    "very_bad": 2.0,
    "horrible": 2.0,
    "very horrible": 2.0,
}
SMOOTHNESS_SCENARIOS = {
    "sm1": SMOOTHNESS_TO_LABEL_1,
    "sm2": {**SMOOTHNESS_TO_LABEL_1, "intermediate": 1.5},
}

# surf1 uses continuous scores, surf2 uses half steps and surf3 retains alternatives.
SURFACE_TO_LABEL_1 = {
    # paved
    "asphalt": 0.3,
    "concrete": 1.2,
    "concrete:lanes": 1.2,
    "concrete:plates": 1.2,
    "paving_stones": 1.1,
    "paving_stones:lanes": 1.1,
    "sett": 1.8,
    "unhewn_cobblestone": 2.0,
    "cobblestone": 2.0,
    "bricks": 1.6,
    "wood": 1.5,
    "grass_paver": 2.0,
    # unpaved
    "dirt": 1.2,
    "compacted": 1.0,
    "ground;mud": 1.7,
    "fine_gravel": 1.5,
    "gravel": 2.0,
    "shells": 2.0,
    "rock": 2.0,
    "pebblestone": 2.0,
    "sand": 2.0,
    "mud": 2.0,
    "grass": 2.0,
}

SURFACE_TO_LABEL_2 = {
    "asphalt": 0.5,
    "concrete": 1.5,
    "concrete:lanes": 1.5,
    "concrete:plates": 1.5,
    "paving_stones": 1.5,
    "paving_stones:lanes": 1.5,
    "sett": 1.5,
    "bricks": 1.5,
    "wood": 1.5,
    "compacted": 1.0,
    "fine_gravel": 1.5,
    "dirt": 1.5,
    "ground;mud": 1.5,
    "unhewn_cobblestone": 2.0,
    "cobblestone": 2.0,
    "grass_paver": 2.0,
    "gravel": 2.0,
    "shells": 2.0,
    "rock": 2.0,
    "pebblestone": 2.0,
    "sand": 2.0,
    "mud": 2.0,
    "grass": 2.0,
}

SURFACE_TO_LABEL_3 = {
    "asphalt": [0.0, 1.0],
    "concrete": [1.0, 2.0],
    "concrete:lanes": [1.0, 2.0],
    "concrete:plates": [1.0, 2.0],
    "paving_stones": [1.0, 2.0],
    "paving_stones:lanes": [1.0, 2.0],
    "wood": [1.0, 2.0],
    "sett": [1.0, 2.0],
    "dirt": [1.0, 2.0],
    "bricks": [1.0, 2.0],
    "ground;mud": [1.0, 2.0],
    "compacted": [1.0, 2.0],
    "fine_gravel": [1.0, 2.0],
    "unhewn_cobblestone": [2.0],
    "cobblestone": [2.0],
    "grass_paver": [2.0],
    "gravel": [2.0],
    "shells": [2.0],
    "rock": [2.0],
    "pebblestone": [2.0],
    "sand": [2.0],
    "mud": [2.0],
    "grass": [2.0],
}

SURFACE_SCENARIOS = {
    "surf1": SURFACE_TO_LABEL_1,
    "surf2": SURFACE_TO_LABEL_2,
    "surf3": SURFACE_TO_LABEL_3,
}
