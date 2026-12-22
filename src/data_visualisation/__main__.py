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

"""CLI: ``uv run python -m src.data_visualisation [--radius-km 30] [--raw-dir DIR] ...``.

Every field of SampleConfig and SamplePaths is an option of the same name, so a new setting or input
needs no change here. ``--help`` lists them with their descriptions and defaults.
"""

from __future__ import annotations

import argparse
from dataclasses import fields
import inspect
from typing import get_type_hints

from src.data_visualisation import config
from src.data_visualisation.pipeline import build_visualisation_sample, write_sample

OPTION_CLASSES = (config.SampleConfig, config.SamplePaths)


def _field_descriptions(cls: type) -> dict[str, str]:
    """Field descriptions from the ``Attributes:`` section of the class docstring."""
    descriptions = {}
    for line in inspect.getdoc(cls).splitlines():
        field_name, separator, description = line.strip().partition(": ")
        if separator and field_name.isidentifier():
            descriptions[field_name] = description
    return descriptions


def parse_args(argv: list[str] | None = None) -> tuple[config.SampleConfig, config.SamplePaths]:
    """Settings and paths from the command line. Fields must convert from a string, such as int, float or Path."""
    parser = argparse.ArgumentParser(
        description="Write road-quality predictions for filtered car readings as map-ready CSV files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    for option_class in OPTION_CLASSES:
        group = parser.add_argument_group(option_class.__name__)
        types, descriptions = get_type_hints(option_class), _field_descriptions(option_class)
        for field in fields(option_class):
            # argparse stores --radius-km under radius_km again, the field name
            group.add_argument(f"--{field.name.replace('_', '-')}", type=types[field.name], default=field.default,
                               help=descriptions[field.name])
    options = vars(parser.parse_args(argv))
    settings = config.SampleConfig(**{field.name: options[field.name] for field in fields(config.SampleConfig)})
    paths = config.SamplePaths(**{field.name: options[field.name] for field in fields(config.SamplePaths)})
    return settings, paths


def main(argv: list[str] | None = None) -> None:
    settings, paths = parse_args(argv)
    sample, rows_after_step = build_visualisation_sample(settings, paths)
    for step, rows in rows_after_step.items():
        print(f"{step:>22}: {rows:>7} readings")
    points_per_class = sample["label_discrete"].value_counts().sort_index().to_dict()
    print(f"{'published':>22}: {len(sample):>7} points, classes {points_per_class}")
    for path in write_sample(sample, rows_after_step, settings, paths):
        print(f"  wrote {path.relative_to(config.PROJECT_ROOT) if path.is_relative_to(config.PROJECT_ROOT) else path}")


if __name__ == "__main__":
    main()
