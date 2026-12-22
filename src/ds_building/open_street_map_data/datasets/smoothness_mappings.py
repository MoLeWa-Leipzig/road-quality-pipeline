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

"""Calculate numeric road-quality scores from OSM smoothness tags."""

import pandas as pd

from src.ds_building.open_street_map_data.datasets.mapping_strategy import SMOOTHNESS_SCENARIOS


def calc_smoothness_scenarios(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Map the original location index to one smoothness score per scenario."""
    return {
        name: df["smoothness"].map(scores).rename("smoothness_num")
        for name, scores in SMOOTHNESS_SCENARIOS.items()
    }
