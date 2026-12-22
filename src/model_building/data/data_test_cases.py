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

"""Pair manual and OSM feature tables and record the settings of each experiment."""

from dataclasses import dataclass

import pandas as pd

from src.model_building.config.experiment_config import ExperimentConfig


@dataclass
class DataTestCaseManualParameters:
    """Parsed parameter values from a manual feature dataset identifier."""

    manual_radius: str | None
    manual_mapping_procedure: str | None
    manual_time_window: str | None
    manual_vehicle_type: str | None


@dataclass
class DataTestCaseOsmParameters:
    """Parsed parameter values from an OSM feature dataset identifier."""

    osm_smoothness_mapping: str | None = None
    osm_surface_mapping: str | None = None
    osm_combination_mapping: str | None = None


@dataclass
class DataTestCase:
    """One experiment dataset combination for a scenario A, B, or C run."""

    case_id: str
    ds_version: str

    osm_ds: pd.DataFrame | None
    osm_ds_id: str | None
    osm_parameters: DataTestCaseOsmParameters

    manual_ds: pd.DataFrame | None
    manual_ds_id: str | None
    manual_parameters: DataTestCaseManualParameters

    def __post_init__(self) -> None:
        """Fail fast if manual and OSM parameter namespaces are accidentally swapped."""
        if not isinstance(self.manual_parameters, DataTestCaseManualParameters):
            raise TypeError("manual_parameters must be DataTestCaseManualParameters.")
        if not isinstance(self.osm_parameters, DataTestCaseOsmParameters):
            raise TypeError("osm_parameters must be DataTestCaseOsmParameters.")


def _parameter_value(parts: list[str], prefix: str) -> str | None:
    """Read a value such as '5.5' from the dataset ID component 'radius5.5'."""
    for part in parts:
        if part.startswith(prefix):
            return part.removeprefix(prefix)
    return None


def _manual_parameters(dataset_id: str) -> DataTestCaseManualParameters:
    """Extract the survey settings without splitting decimal values at the dot."""
    parts = dataset_id.split("_")
    return DataTestCaseManualParameters(
        manual_radius=_parameter_value(parts, "radius"),
        manual_mapping_procedure=_parameter_value(parts, "mappingprocedure"),
        manual_time_window=_parameter_value(parts, "timewindow"),
        manual_vehicle_type=_parameter_value(parts, "vehicletype"),
    )


def _osm_parameters(dataset_id: str | None) -> DataTestCaseOsmParameters:
    """Read the three mapping choices from an ID such as sm2_surf3_c4."""
    if dataset_id is None:
        return DataTestCaseOsmParameters()

    parts = dataset_id.split("_")
    return DataTestCaseOsmParameters(
        osm_smoothness_mapping=_parameter_value(parts, "sm"),
        osm_surface_mapping=_parameter_value(parts, "surf"),
        osm_combination_mapping=_parameter_value(parts, "c"),
    )


def _build_case(
    datasets: dict[str, dict[str, pd.DataFrame]],
    config: ExperimentConfig,
    manual_id: str,
    osm_id: str | None = None,
) -> DataTestCase:
    """Attach the feature tables and their metadata to one experiment case."""
    osm = datasets["osm"][osm_id] if osm_id is not None else None
    # Existing manual-only run IDs end in the literal string "__None".
    case_id = config.get_case_id(manual_ds_id=manual_id, osm_ds_id=str(osm_id))
    return DataTestCase(
        case_id=case_id,
        ds_version=config.ds_version,
        manual_ds=datasets["manual"][manual_id],
        manual_ds_id=manual_id,
        manual_parameters=_manual_parameters(manual_id),
        osm_ds=osm,
        osm_ds_id=osm_id,
        osm_parameters=_osm_parameters(osm_id),
    )


def get_test_dataset_configurations(
    feature_datasets: dict[str, dict[str, pd.DataFrame]],
    experiment_config: ExperimentConfig,
) -> list[DataTestCase]:
    """Build the dataset pairs in the original run order for each training scenario."""
    cases = []
    if experiment_config.case_type == "A":
        # Manual training and testing.
        for manual_id in feature_datasets["manual"]:
            cases.append(_build_case(feature_datasets, experiment_config, manual_id))

    elif experiment_config.case_type == "B":
        # Add each OSM training source to the same manual dataset in turn.
        for manual_id in feature_datasets["manual"]:
            for osm_id in feature_datasets["osm"]:
                cases.append(_build_case(feature_datasets, experiment_config, manual_id, osm_id))

    elif experiment_config.case_type == "C":
        # Evaluate each OSM training source against all manual test sets.
        for osm_id in feature_datasets["osm"]:
            for manual_id in feature_datasets["manual"]:
                cases.append(_build_case(feature_datasets, experiment_config, manual_id, osm_id))

    else:
        raise ValueError(f"Unknown test case: {experiment_config.case_type}")

    return cases
