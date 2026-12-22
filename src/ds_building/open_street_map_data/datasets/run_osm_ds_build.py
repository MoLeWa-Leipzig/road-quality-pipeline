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

"""Map OSM tags to 24 label scenarios and join each scenario to street measurements."""

from itertools import product
from pathlib import Path

import pandas as pd

from src.ds_building.open_street_map_data.datasets.combination_mappings import (
    calc_save_combination_scenarios,
)
from src.ds_building.open_street_map_data.datasets.smoothness_mappings import (
    calc_smoothness_scenarios,
)
from src.ds_building.open_street_map_data.datasets.surface_mappings import calc_surface_scenarios
from src.project_config import MIN_SPEED_KMH, VEHICLE_TYPE

LABEL_COLUMNS = ["lat", "lon", "label", "smoothness", "surface", "smoothness_score", "surface_score"]


def clean_labeled_locations(df: pd.DataFrame) -> pd.DataFrame:
    """Keep distinct rows with at least one tag, preserving their original indices."""
    return df.dropna(subset=["smoothness", "surface"], how="all").drop_duplicates()


def build_mapped_labels(labeled_location_file: str | Path, ds_save_dir: str | Path) -> None:
    """Score each tag once per mapping and combine all smoothness and surface variants."""
    locations = clean_labeled_locations(pd.read_parquet(labeled_location_file))
    smoothness = calc_smoothness_scenarios(locations)
    surfaces = calc_surface_scenarios(locations)

    pairs = product(smoothness.items(), surfaces.items())
    for (sm_name, sm_scores), (surf_name, surf_scores) in pairs:
        calc_save_combination_scenarios(
            locations, sm_name, surf_name, sm_scores, surf_scores, ds_save_dir
        )
    print(f"Mapped {len(locations)} locations across {len(smoothness) * len(surfaces)} tag pairs.")


def _files(directory: Path, suffix: str) -> list[Path]:
    """Read input files in a reproducible order, accepting mixed-case extensions."""
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == suffix)


def _load_street_readings(
    directory: Path, min_speed_threshold: float, vehicle_type: str
) -> pd.DataFrame:
    """Keep readings of the configured vehicle type strictly above the speed threshold."""
    streets = pd.concat(
        [pd.read_csv(path) for path in _files(directory, ".csv")], ignore_index=True
    )
    streets["speed"] = pd.to_numeric(streets["speed"], errors="coerce")
    return streets.loc[
        (streets["speed"] > min_speed_threshold) & (streets["vehicleType"] == vehicle_type)
    ]


def join_labels_to_streets(
    read_dir_labels: str | Path,
    read_dir_street: str | Path,
    out_dir: str | Path,
    min_speed_threshold: float = MIN_SPEED_KMH,
    vehicle_type: str = VEHICLE_TYPE,
) -> None:
    """Join on exact coordinates, retaining one row per reading and distinct candidate label."""
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    streets = _load_street_readings(Path(read_dir_street), min_speed_threshold, vehicle_type)
    files = _files(Path(read_dir_labels), ".parquet")
    for path in files:
        labels = pd.read_parquet(path, columns=LABEL_COLUMNS).dropna(subset=["label"])
        joined = streets.merge(labels, on=["lat", "lon"], how="inner")
        joined.to_parquet(output / path.name.replace("labels", "dataset"), index=False)
    print(f"Built {len(files)} OSM datasets from {len(streets)} eligible readings.")


def main() -> None:
    """Build mapped OSM labels and joined OSM street datasets."""
    root = Path("data/open_street_map")
    locations = root / "label_steps/labeled_location_data/labeled_locations.parquet"
    labels = root / "label_steps/mapped_labels"
    build_mapped_labels(locations, labels)
    join_labels_to_streets(labels, "data/molewa/raw", root / "datasets")


if __name__ == "__main__":
    main()
