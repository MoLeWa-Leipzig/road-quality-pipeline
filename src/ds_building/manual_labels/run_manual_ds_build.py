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

"""Build labelled datasets from sensor readings and manual ratings.

Run this module to build all three variants (`single`, `average` and
`mostfrequent`) or call `run_pipeline` to build one variant.
"""

import argparse
import os
from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.ds_building.manual_labels import labels_first, street_first, utils
from src.project_config import MIN_SPEED_KMH, VEHICLE_TYPE


@dataclass
class ManualLabelsConfig:
    """Configuration for the manual-label dataset build."""

    labels_path: str
    street_path: str
    output_dir: str

    mapping_type: str = "labels_first"
    mapping_procedure: str = "average"
    vehicle_type: str = VEHICLE_TYPE

    speed_threshold: float = MIN_SPEED_KMH
    time_window_s: int = 60
    radius: float = 5


MAPPING_PROCEDURES = {
    "labels_first": ("single", "average"),
    "street_first": ("mostfrequent",),
}
DEFAULT_LABELS_PATH = "data/molewa/labels"
DEFAULT_STREET_PATH = "data/molewa/raw"
DEFAULT_OUTPUT_DIR = "data/molewa/datasets"


def build_labels_first_dataset(
    df_labels: pd.DataFrame,
    df_street: pd.DataFrame,
    config: ManualLabelsConfig,
) -> list[dict[str, Any]]:
    """Build a dataset by assigning nearby street measurements to manual labels."""
    first_sort_dict = labels_first.compute_first_sort_dict(
        df_labels,
        df_street,
        speed_threshold=config.speed_threshold,
        radius=config.radius,
    )
    vehicle_type_dict = labels_first.compute_vehicle_type_dict(
        df_labels,
        first_sort_dict,
        time_window_s=config.time_window_s,
    )
    return labels_first.create_data_set(
        df_labels,
        vehicle_type_dict,
        mapping_procedure=config.mapping_procedure,
        vehicle_type=config.vehicle_type,
    )


def build_street_first_dataset(
    df_labels: pd.DataFrame,
    df_street: pd.DataFrame,
    config: ManualLabelsConfig,
) -> list[dict[str, Any]]:
    """Build a dataset by assigning nearby manual labels to street measurements."""
    vehicle_type_dict = street_first.compute_vehicle_type_dict(
        df_labels,
        df_street,
        speed_threshold=config.speed_threshold,
        radius=config.radius,
        time_window_s=config.time_window_s,
    )
    return street_first.create_data_set(
        df_street,
        vehicle_type_dict,
        mapping_procedure=config.mapping_procedure,
        vehicle_type=config.vehicle_type,
    )


def output_path_for_config(config: ManualLabelsConfig) -> str:
    """Return the base output path for the configured pipeline mode."""
    filename = (
        "manual_dataset_"
        f"radius{config.radius}_"
        f"mappingprocedure{config.mapping_procedure}_"
        f"timewindow{config.time_window_s}s_"
        f"vehicletype{config.vehicle_type}"
    )

    return os.path.join(config.output_dir, config.mapping_type, filename)


def save_dataset(data_set: list[dict[str, Any]], file_path: str) -> None:
    """Save a dataset to a Parquet file."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    pd.DataFrame(data_set).to_parquet(
        f"{file_path}.parquet",
        index=False,
    )


def validate_config(config: ManualLabelsConfig) -> None:
    """Validate mapping type and procedure compatibility."""
    procedures = MAPPING_PROCEDURES.get(config.mapping_type)
    if procedures is None:
        raise ValueError("mapping_type must be 'labels_first' or 'street_first'.")
    if config.mapping_procedure not in procedures:
        raise ValueError(
            f"Unsupported {config.mapping_type} mapping procedure: {config.mapping_procedure}. "
            f"Use one of {procedures}."
        )


def run_pipeline(config: ManualLabelsConfig) -> str:
    """Run the configured manual-label pipeline and return the output base path."""
    validate_config(config)

    return _build_and_save(
        utils.load_data(config.labels_path), utils.load_data(config.street_path), config
    )


def _build_and_save(
    df_labels: pd.DataFrame, df_street: pd.DataFrame, config: ManualLabelsConfig
) -> str:
    """Build one variant from loaded inputs and return its base output path."""
    if config.mapping_type == "labels_first":
        data_set = build_labels_first_dataset(df_labels, df_street, config)
    else:
        data_set = build_street_first_dataset(df_labels, df_street, config)

    file_path = output_path_for_config(config)
    save_dataset(data_set, file_path)
    return file_path


def run_default_pipelines(
    labels_path: str = DEFAULT_LABELS_PATH,
    street_path: str = DEFAULT_STREET_PATH,
    output_dir: str = DEFAULT_OUTPUT_DIR,
) -> None:
    """Run all default manual-label dataset variants."""
    df_labels = utils.load_data(labels_path)
    df_street = utils.load_data(street_path)
    for mapping_type, procedures in MAPPING_PROCEDURES.items():
        for procedure in procedures:
            config = ManualLabelsConfig(
                labels_path, street_path, output_dir,
                mapping_type=mapping_type,
                mapping_procedure=procedure,
            )
            print(f"Building {mapping_type} dataset with {procedure} matching.")
            output_path = _build_and_save(df_labels, df_street, config)
            print(f"Saved dataset to {output_path}.parquet")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build manual-label road-quality datasets.",
    )
    parser.add_argument("--labels-path", default=DEFAULT_LABELS_PATH)
    parser.add_argument("--street-path", default=DEFAULT_STREET_PATH)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    """Parse CLI arguments and run all default manual-label dataset variants."""
    args = _parse_args()
    run_default_pipelines(
        labels_path=args.labels_path,
        street_path=args.street_path,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
