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

"""Group sensor readings for manual hold-outs, OSM sampling and ANN validation."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
from sklearn.model_selection import train_test_split

from src.model_building.config.experiment_config import ExperimentConfig
from src.model_building.config.model_config import ANNModelConfig
from src.model_building.data.data_test_cases import DataTestCase
from src.model_building.data.model_data import ModelData
from src.model_building.features.features import label_category_from_continuous

READING_KEY_COLS = ["timestamp", "longitude", "latitude"]


def get_reading_ids(data_set: pd.DataFrame) -> pd.Series:
    """Give rows with the same timestamp and coordinates a shared ID across both sources."""
    return pd.util.hash_pandas_object(data_set[READING_KEY_COLS], index=False)


def _most_frequent_class(classes: pd.Series) -> str:
    """Use the first class in alphabetical order when several classes tie."""
    modes = classes.mode()
    return modes.iloc[0]


def _draw_group_ids(
    labels: pd.Series, groups: pd.Series, test_size: float, random_state: int
) -> pd.Index:
    """Draw a fraction of distinct readings, stratified by their most frequent class."""
    classes = label_category_from_continuous(labels)
    # Stratify by reading so multiple labels for one reading stay together.
    classes_by_reading = classes.groupby(groups.to_numpy())
    group_classes = classes_by_reading.agg(_most_frequent_class)

    _, held_out = train_test_split(
        group_classes.index,
        stratify=group_classes,
        random_state=random_state,
        test_size=test_size,
    )
    return pd.Index(held_out)


def _feasible_sample_size(
    requested: int, available_classes: pd.Series, target_shares: pd.Series
) -> int:
    """Limit the whole sample by the scarcest class to avoid sampling with replacement."""
    available = available_classes.value_counts()
    sample_size = requested
    for category, share in target_shares.items():
        if share > 0:
            # With 50 available rows at a target share of 25%, at most 200 rows fit.
            limit = int(available.get(category, 0) / share)
            sample_size = min(sample_size, limit)
    return sample_size


def _sample_osm_training(
    osm: pd.DataFrame,
    manual_train_y: pd.Series,
    test_ids: pd.Index,
    config: ExperimentConfig,
    random_state: int,
) -> pd.DataFrame:
    """Match the manual training class mix while retaining continuous OSM targets."""
    reading_ids = get_reading_ids(osm)
    # Manual and OSM rows can originate from the same sensor reading.
    in_manual_test = reading_ids.isin(test_ids)
    eligible = osm.loc[~in_manual_test].copy()
    eligible["reading_id"] = reading_ids[~in_manual_test]

    manual_classes = label_category_from_continuous(manual_train_y)
    target_shares = manual_classes.value_counts(normalize=True)
    osm_classes = label_category_from_continuous(eligible[config.label_column])

    # Both modes are capped by the available rows in each class.
    if config.all_osm_data:
        requested = len(osm)
    else:
        requested = len(manual_train_y)

    sample_size = _feasible_sample_size(requested, osm_classes, target_shares)

    parts = []
    for category, share in target_shares.items():
        candidates = eligible.loc[osm_classes == category]
        count = round(sample_size * share)
        parts.append(candidates.sample(n=count, random_state=random_state))

    sample = pd.concat(parts)
    shuffled = sample.sample(frac=1, random_state=random_state)
    return shuffled.reset_index(drop=True)


def _split_manual_dataset(
    test_case: DataTestCase, config: ExperimentConfig, random_state: int
) -> tuple[ModelData, pd.Index]:
    """Build the shared manual split and keep the test IDs for excluding OSM readings."""
    manual = test_case.manual_ds
    if manual is None or test_case.manual_ds_id is None:
        raise ValueError(f"Manual data is required for {test_case.case_id}.")

    features = manual[config.features]
    labels = manual[config.label_column]
    reading_ids = get_reading_ids(manual)
    test_ids = _draw_group_ids(labels, reading_ids, config.test_set_percentage, random_state)
    is_test = reading_ids.isin(test_ids)

    split = ModelData(
        test_case_id=test_case.case_id,
        random_state=random_state,
        manual_train_x=features.loc[~is_test],
        manual_train_y=labels.loc[~is_test],
        manual_train_groups=reading_ids.loc[~is_test],
        osm_train_x=pd.DataFrame(),
        osm_train_y=pd.Series(),
        test_x=features.loc[is_test],
        test_y=labels.loc[is_test],
    )
    return split, test_ids


def split_data_for_test_case(
    test_case: DataTestCase, experiment_config: ExperimentConfig, random_state: int = 42
) -> ModelData:
    """Use the same manual test readings for all three training scenarios."""
    case = test_case.case_id
    if not case.startswith(("case_a", "case_b", "case_c")):
        raise ValueError(f"Unknown test case: {case}")

    manual_split, test_ids = _split_manual_dataset(test_case, experiment_config, random_state)

    # A trains on manual ratings only.
    if case.startswith("case_a"):
        return manual_split

    # B and C use the same OSM sample, matched to the manual training distribution.
    if test_case.osm_ds is None or test_case.osm_ds_id is None:
        raise ValueError(f"OSM data is required for {case}.")

    sample = _sample_osm_training(
        test_case.osm_ds, manual_split.manual_train_y, test_ids, experiment_config, random_state
    )
    mixed = replace(
        manual_split,
        osm_train_x=sample[experiment_config.features],
        osm_train_y=sample[experiment_config.label_column],
        osm_train_groups=sample["reading_id"],
    )

    # B trains on both sources.
    if case.startswith("case_b"):
        return mixed

    # C uses the manual ratings for sampling and testing only.
    return replace(
        mixed,
        manual_train_x=pd.DataFrame(),
        manual_train_y=pd.Series(),
        manual_train_groups=pd.Series(),
    )


def build_stratified_shuffle_split_datasets(
    test_case: DataTestCase, experiment_config: ExperimentConfig
) -> list[ModelData]:
    """Use the repeat number as the seed for each grouped hold-out."""
    splits = []
    for seed in range(experiment_config.cross_validation_k):
        splits.append(split_data_for_test_case(test_case, experiment_config, random_state=seed))
    return splits


def _groups_or_row_ids(train_y: pd.Series, train_groups: pd.Series, source_name: str) -> pd.Series:
    """Use source-specific row IDs when no reading IDs were supplied."""
    if train_y.empty or not train_groups.empty:
        return train_groups
    return pd.Series(
        [f"{source_name}_{i}" for i in range(len(train_y))],
        index=train_y.index,
    )


def _get_validation_group_ids(
    data: ModelData,
    manual_groups: pd.Series,
    osm_groups: pd.Series,
    fraction: float,
    random_state: int,
) -> pd.Index:
    """Select validation readings once across both sources.

    Shared readings follow the manual split. Only readings exclusive to OSM
    need a separate draw, stratified by their OSM labels.
    """
    manual_ids = pd.Index([])
    if not data.manual_train_y.empty:
        manual_ids = _draw_group_ids(data.manual_train_y, manual_groups, fraction, random_state)

    osm_only = ~osm_groups.isin(manual_groups)
    if not osm_only.any():
        return manual_ids

    osm_ids = _draw_group_ids(
        data.osm_train_y[osm_only], osm_groups[osm_only], fraction, random_state
    )
    if manual_ids.empty:
        return osm_ids
    return manual_ids.append(osm_ids)


def split_model_data_for_validation(
    model_data: ModelData, model_config: ANNModelConfig, random_state: int = 42
) -> ModelData:
    """Reserve validation readings across both sources without changing the manual test set."""
    manual_groups = _groups_or_row_ids(
        model_data.manual_train_y, model_data.manual_train_groups, "manual"
    )
    osm_groups = _groups_or_row_ids(model_data.osm_train_y, model_data.osm_train_groups, "osm")
    try:
        validation_ids = _get_validation_group_ids(
            model_data, manual_groups, osm_groups, model_config.val_set_percentage, random_state
        )
    except ValueError as error:
        raise ValueError(f"Could not create a stratified ANN validation split. {error}") from error

    # Apply the same validation IDs to both sources.
    manual_val = manual_groups.isin(validation_ids)
    osm_val = osm_groups.isin(validation_ids)
    return replace(
        model_data,
        manual_train_x=model_data.manual_train_x[~manual_val],
        manual_train_y=model_data.manual_train_y[~manual_val],
        manual_train_groups=manual_groups[~manual_val],
        manual_val_x=model_data.manual_train_x[manual_val],
        manual_val_y=model_data.manual_train_y[manual_val],
        osm_train_x=model_data.osm_train_x[~osm_val],
        osm_train_y=model_data.osm_train_y[~osm_val],
        osm_train_groups=osm_groups[~osm_val],
        osm_val_x=model_data.osm_train_x[osm_val],
        osm_val_y=model_data.osm_train_y[osm_val],
    )
