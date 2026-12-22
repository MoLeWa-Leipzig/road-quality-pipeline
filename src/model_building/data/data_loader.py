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

"""Build model features from labelled readings or load the saved Parquet tables."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.model_building.features import features
from src.project_config import MIN_SPEED_KMH

REQUIRED_NUMBER_COLS = [
    *features.VIBRATION_COLUMNS,
    features.SPEED_COLUMN,
    "longitude",
    "latitude",
]
FEATURE_COLS = features.FEATURE_COLS
LABEL_SCORES = {name: float(i) for i, name in enumerate(features.CLASS_NAMES)}

METADATA_COLS = [
    "label",
    "timestamp",
    "longitude",
    "latitude",
]


@dataclass(frozen=True)
class DataConfig:
    """Configuration for building or loading model feature datasets.

    Attributes:
        osm_ds_dir: Directory containing OpenStreetMap-labelled Parquet datasets.
        manual_ds_dir: Directory containing manually labelled Parquet datasets.
        feature_ds_dir: Optional output/input directory for saved feature datasets.
        skip_feature_build_if_exists: Reuse the cache if both sources have Parquet files.
        min_speed_threshold: Speed in km/h that a reading must exceed.
    """

    osm_ds_dir: str
    manual_ds_dir: str
    feature_ds_dir: str | None
    skip_feature_build_if_exists: bool
    min_speed_threshold: float = MIN_SPEED_KMH


def _parse_label_num(label_num: str | float | int) -> float:
    """Convert text or numeric road-quality labels to numeric label values."""
    if isinstance(label_num, str):
        label_num = label_num.strip().lower()
        if label_num in LABEL_SCORES:
            return LABEL_SCORES[label_num]
    return float(label_num)


def _filter_by_min_speed(df: pd.DataFrame, min_speed_threshold: float) -> pd.DataFrame:
    """Apply the same speed filter to fresh readings and cached features."""
    if "speed" not in df.columns:
        raise ValueError("Missing required column: speed")
    df["speed"] = pd.to_numeric(df["speed"], errors="coerce")
    return df.loc[df["speed"] > min_speed_threshold].copy()


def _prepare_readings(raw: pd.DataFrame, min_speed_threshold: float) -> pd.DataFrame:
    """Standardise coordinate names, parse readings and labels, then filter by speed."""
    raw = raw.rename(columns={"lon": "longitude", "lat": "latitude"})
    required = ["timestamp", "label"] + REQUIRED_NUMBER_COLS
    missing = [column for column in required if column not in raw.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    readings = raw[required].copy()
    for column in REQUIRED_NUMBER_COLS:
        if column != "speed":
            readings[column] = pd.to_numeric(readings[column], errors="coerce")
    readings["timestamp"] = pd.to_datetime(readings["timestamp"], format="mixed")
    readings["label"] = readings["label"].map(_parse_label_num)
    return _filter_by_min_speed(readings, min_speed_threshold)


def _build_feature_group(
    directory: Path, source: str, min_speed_threshold: float
) -> dict[str, pd.DataFrame]:
    """Build one feature table per mapping, including nested manual dataset folders."""
    datasets = {}
    for path in directory.rglob("*.parquet"):
        dataset_id = path.stem.removeprefix(f"{source}_dataset_")
        readings = _prepare_readings(pd.read_parquet(path), min_speed_threshold)
        scored = features.add_scores(readings)
        datasets[dataset_id] = scored[FEATURE_COLS + METADATA_COLS]
    return datasets


def _save_feature_group(
    datasets: dict[str, pd.DataFrame], cache_dir: Path, source: str
) -> None:
    """Store each mapping in the cache folder for its source."""
    if not datasets:
        return

    directory = cache_dir / source
    directory.mkdir(parents=True, exist_ok=True)
    for dataset_id, table in datasets.items():
        table.to_parquet(directory / f"{source}_feature_ds_{dataset_id}.parquet")


def _read_feature_group(
    cache_dir: Path, source: str, min_speed_threshold: float
) -> dict[str, pd.DataFrame]:
    """Restore the original dataset IDs, including decimal radii such as radius5.5."""
    datasets = {}
    for path in (cache_dir / source).glob("*.parquet"):
        dataset_id = path.stem.removeprefix(f"{source}_feature_ds_")
        table = pd.read_parquet(path)
        datasets[dataset_id] = _filter_by_min_speed(table, min_speed_threshold)
    return datasets


def _has_cached_features(cache_dir: Path) -> bool:
    """Reuse the cache only when both source folders contain Parquet tables."""
    for source in ("osm", "manual"):
        if not any((cache_dir / source).glob("*.parquet")):
            return False
    return True


def load_feature_ds(config: DataConfig) -> dict[str, dict[str, pd.DataFrame]]:
    """Load both feature groups from cache or rebuild both from labelled inputs."""
    cache_dir = Path(config.feature_ds_dir) if config.feature_ds_dir else None
    min_speed = config.min_speed_threshold

    if config.skip_feature_build_if_exists and cache_dir and _has_cached_features(cache_dir):
        print(f"Loading cached features from {cache_dir}.")
        return {
            "osm": _read_feature_group(cache_dir, "osm", min_speed),
            "manual": _read_feature_group(cache_dir, "manual", min_speed),
        }

    print("Building features from labelled OSM and manual datasets.")
    osm = _build_feature_group(Path(config.osm_ds_dir), "osm", min_speed)
    manual = _build_feature_group(Path(config.manual_ds_dir), "manual", min_speed)

    if cache_dir:
        _save_feature_group(osm, cache_dir, "osm")
        _save_feature_group(manual, cache_dir, "manual")
        print(f"Saved {len(osm)} OSM and {len(manual)} manual feature tables to {cache_dir}.")

    return {"osm": osm, "manual": manual}
