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

"""Build reproducible augmented copies of manual readings and feature tables."""

from pathlib import Path

import pandas as pd

from src.data_augmentation.data_augmentation import VibrationAugmenter


AUGMENTATION_SEEDS = {
    "average": 548613720,
    "mostfrequent": 1425025783,
    "single": 3185540658,
}

DATASET_DIRS = [
    (
        Path("data/molewa/datasets/labels_first"),
        Path("data/molewa/datasets_augmented/labels_first"),
    ),
    (
        Path("data/molewa/datasets/street_first"),
        Path("data/molewa/datasets_augmented/street_first"),
    ),
    (
        Path("data/molewa/model_building/feature_ds/manual"),
        Path("data/molewa/model_building/feature_ds_augmented/manual"),
    ),
]


def get_seed(file_path: Path) -> int:
    """Use the same seed for a mapping procedure and its corresponding feature table."""
    _, _, suffix = file_path.stem.partition("mappingprocedure")
    mapping_procedure = suffix.split("_", 1)[0]
    return AUGMENTATION_SEEDS[mapping_procedure]


def augment_file(source_path: Path, output_dir: Path) -> tuple[int, int]:
    """Write a separate augmented Parquet file and return the before and after row counts."""
    dataset = pd.read_parquet(source_path)

    augmenter = VibrationAugmenter(random_state=get_seed(source_path))
    augmented = augmenter.augment_dataset(dataset)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / source_path.name
    augmented.to_parquet(output_path, index=False)

    print(f"{source_path.name}: {len(dataset):,} -> {len(augmented):,} rows")
    return len(dataset), len(augmented)


def main() -> None:
    """Process each input directory in filename order and report the total row counts."""
    source_rows = 0
    augmented_rows = 0

    for source_dir, output_dir in DATASET_DIRS:
        for source_path in sorted(source_dir.glob("*.parquet")):
            source_count, augmented_count = augment_file(source_path, output_dir)
            source_rows += source_count
            augmented_rows += augmented_count

    print(f"Total: {source_rows:,} -> {augmented_rows:,} rows")


if __name__ == "__main__":
    main()
