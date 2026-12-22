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

"""Combine smoothness and surface scores into final label scenarios."""

from pathlib import Path

import pandas as pd

from src.ds_building.open_street_map_data.datasets.mapping_strategy import COMBINATION_SCENARIOS

LOCATION_COLUMNS = ["lat", "lon", "smoothness", "surface"]


def _score_rows(
    locations: pd.DataFrame, smoothness: pd.Series, surfaces: list[pd.Series]
) -> pd.DataFrame:
    """Stack the surface alternatives in column order, retaining each original row index."""
    base = locations[LOCATION_COLUMNS].assign(smoothness_score=smoothness)
    return pd.concat(
        [base.assign(surface_score=surface, old_idx=locations.index) for surface in surfaces],
        ignore_index=True,
    )


def _distinct_labels(labels: pd.DataFrame) -> pd.DataFrame:
    """Keep different labels for the same location, preserving the saved table layout."""
    labels = labels.sort_values(["surface", "old_idx"])
    labels = labels.drop_duplicates(subset=[*LOCATION_COLUMNS, "label"], keep="first")
    return labels[[*LOCATION_COLUMNS, "smoothness_score", "surface_score", "label", "old_idx"]].copy()


def calc_save_combination_scenarios(
    df: pd.DataFrame,
    sm_scenario: str,
    surf_scenario: str,
    sm_score_column: pd.Series,
    surf_score_columns: list[pd.Series],
    save_dir: str | Path,
) -> None:
    """Write one Parquet per strategy, keeping distinct labels for the same location."""
    output = Path(save_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = _score_rows(df, sm_score_column, surf_score_columns)
    smoothness = rows["smoothness_score"]
    surface = rows["surface_score"]
    prefer_smoothness = smoothness.fillna(surface)
    prefer_surface = surface.fillna(smoothness)

    for case_id in COMBINATION_SCENARIOS:
        if case_id == "c1":
            labels = rows.assign(label=prefer_smoothness)
        elif case_id == "c2":
            labels = rows.assign(label=prefer_surface)
        elif case_id == "c3":
            # Average the available scores, even if only one tag is present.
            scores = rows[["smoothness_score", "surface_score"]]
            labels = rows.assign(label=scores.mean(axis=1, skipna=True))
        elif case_id == "c4":
            # Each score contributes a row. Equal labels collapse in the next step.
            by_smoothness = rows.assign(label=prefer_smoothness)
            by_surface = rows.assign(label=prefer_surface)
            labels = pd.concat([by_smoothness, by_surface], ignore_index=True)
        else:
            raise ValueError(f"Unknown combination scenario: {case_id}")

        labels = _distinct_labels(labels)
        labels["sm_scenario"] = sm_scenario
        labels["surf_scenario"] = surf_scenario
        labels["comb_scenario"] = case_id
        filename = f"osm_labels_{sm_scenario}_{surf_scenario}_{case_id}.parquet"
        labels.to_parquet(output / filename, index=False)
