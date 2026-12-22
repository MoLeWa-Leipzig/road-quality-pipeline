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

"""Calculate numeric road-quality scores from OSM surface tags."""

import pandas as pd

from src.ds_building.open_street_map_data.datasets.mapping_strategy import SURFACE_SCENARIOS


def _alternative_scores(surface: pd.Series, scores: dict[str, list[float]]) -> list[pd.Series]:
    """Keep the second surf3 score missing when a surface has only one candidate."""
    first = {tag: values[0] for tag, values in scores.items()}
    second = {tag: values[1] for tag, values in scores.items() if len(values) > 1}
    return [
        surface.map(first).rename("surface_num"),
        surface.map(second).rename("surface_num2"),
    ]


def calc_surface_scenarios(df: pd.DataFrame) -> dict[str, list[pd.Series]]:
    """Return one score column for surf1 and surf2 and two aligned columns for surf3."""
    surface = df["surface"]
    scenarios = {}
    for name, scores in SURFACE_SCENARIOS.items():
        if name == "surf3":
            scenarios[name] = _alternative_scores(surface, scores)
        else:
            scenarios[name] = [surface.map(scores).rename("surface_num")]
    return scenarios
