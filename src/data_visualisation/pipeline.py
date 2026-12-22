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

"""Build the map sample and record how many readings remain after each filter."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_visualisation import config
from src.data_visualisation.area import on_car_roads, outside_excluded_areas, within_radius
from src.data_visualisation.inference import add_labels, load_winner_model, winner_run_id
from src.data_visualisation.junctions import load_junctions
from src.data_visualisation.privacy import anonymise, cut_at_junctions, thin_to_single_pass
from src.data_visualisation.readings import keep_moving, load_car_readings


def build_visualisation_sample(
    settings: config.SampleConfig = config.SampleConfig(),
    paths: config.SamplePaths = config.SamplePaths(),
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return the map sample and the number of readings left after each filter.

    Trips are cut first, on all car readings including slow ones, because a trip's true start and end
    are often below the speed threshold or outside the radius.
    """
    readings = load_car_readings(paths.raw_dir)
    rows_after_step = {"car_readings": len(readings)}

    junctions = load_junctions(paths.payload_dir)
    readings = cut_at_junctions(
        readings,
        junctions,
        min_m=settings.junction_min_m,
        snap_m=settings.junction_snap_m,
        gap_s=settings.trip_gap_s,
    )
    rows_after_step["cut_at_junctions"] = len(readings)

    readings = keep_moving(readings)
    rows_after_step["moving"] = len(readings)

    readings = within_radius(readings, settings.centre_lat, settings.centre_lon, settings.radius_km)
    rows_after_step["within_radius"] = len(readings)

    readings = on_car_roads(readings, paths.road_locations, settings.max_road_distance_m)
    rows_after_step["on_car_roads"] = len(readings)

    # Sample first so changing an exclusion polygon leaves the other grid cells unchanged.
    rng = np.random.default_rng(settings.seed)
    readings = thin_to_single_pass(readings, settings.cell_m, rng)
    rows_after_step["single_pass"] = len(readings)

    readings = outside_excluded_areas(readings, paths.excluded_areas)
    rows_after_step["outside_excluded_areas"] = len(readings)

    model = load_winner_model(paths.winner_model)
    labelled_readings = add_labels(readings, model, settings.label_decimals)
    sample = anonymise(labelled_readings, settings.coordinate_decimals)
    return sample, rows_after_step


def write_sample(
    sample: pd.DataFrame,
    rows_after_step: dict[str, int],
    settings: config.SampleConfig,
    paths: config.SamplePaths = config.SamplePaths(),
) -> list[Path]:
    """Write the sample once per language in COLUMN_NAMES and a JSON summary of model, settings and row counts.

    The CSVs differ only in their column names. Returns the paths of the CSVs, then of the summary.
    """
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    written_files = []
    for language, column_names in config.COLUMN_NAMES.items():
        sample_file = paths.output_dir / config.SAMPLE_FILE.format(language=language)
        sample.rename(columns=column_names).to_csv(sample_file, index=False)
        written_files.append(sample_file)

    summary_file = paths.output_dir / config.SUMMARY_FILE
    summary = {
        "winner_run_id": winner_run_id(paths.winner_model),
        "settings": asdict(settings),
        "rows_after_step": rows_after_step,
    }
    summary_file.write_text(json.dumps(summary, indent=2) + "\n")
    written_files.append(summary_file)
    return written_files
