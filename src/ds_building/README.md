# Building the datasets

[Project overview](../../README.md) · [Matching methodology](../../docs/methodology.md#matching-the-two-recordings) · [Model inputs](../model_building/README.md#input-data)

The two builds start from the same car readings. They use different sources for the target score and write separate Parquet files. The main study used the manual datasets.

| Build | Input alongside `data/molewa/raw/*.csv` | Output |
| --- | --- | --- |
| [Manual ratings](manual_labels/README.md) | Passenger ratings in `data/molewa/labels/*.csv` | Three matching variants under `data/molewa/datasets/` |
| [OpenStreetMap](open_street_map_data/README.md) | Road geometry and tags from Overpass | 24 label scenarios under `data/open_street_map/datasets/` |

## Dataset builds

Both commands run from the repository root after [dependency installation](../../README.md#getting-started). Each build reads every CSV in the input directory. A combined file alongside its original parts duplicates those rows.

The manual build uses [sensor readings and passenger ratings](manual_labels/README.md#inputs) from local CSV files.

```sh
uv run --locked python -m src.ds_building.run_ds_building --manual
```

The OSM build sends previously unrequested coordinates to public Overpass servers before filtering by vehicle type and speed. Sensitive locations therefore need to be excluded from the input CSVs before the crawl.

```sh
uv run --locked python -m src.ds_building.run_ds_building --osm
```

With no flag or `--all`, the [runner](run_ds_building.py) builds the manual datasets first, then the OSM datasets. The source guides cover path overrides and intermediate files.

## Feature tables and cache reuse

The [data loader](../model_building/data/data_loader.py) reads the labelled Parquet files, calculates the [eight study features](../../docs/methodology.md#from-readings-to-features) and caches the tables under `data/molewa/model_building/feature_ds/`. The `manual/` and `osm/` subdirectories keep the sources separate.

The loader reuses the cache when both subdirectories contain Parquet files and `skip_feature_build_if_exists` is true.

The cache does not detect input changes. Setting `SKIP_FEATURE_BUILD_IF_EXISTS = False` in the [experiment defaults](../experiments/experiment_config_defaults.py) rebuilds the tables on the next local run. A fresh cache directory prevents reuse of tables for removed or renamed datasets.

## Optional data augmentation

The [augmentation script](../data_augmentation/build_augmented_datasets.py) creates separate copies of the manual datasets and feature tables. It keeps the originals and adds transformed readings for less frequent labels using jitter, rotation or reflection. It recalculates any derived scores present in the input.

```sh
uv run --locked python -m src.data_augmentation.build_augmented_datasets
```

The script writes to `data/molewa/datasets_augmented/` and `data/molewa/model_building/feature_ds_augmented/manual/`. The [reported comparison](../../docs/results.md) used the original tables.
