# Building OpenStreetMap datasets

[Dataset builds](../README.md) · [OpenStreetMap experiment](../../../docs/osm-part.md) · [Map export](../../data_visualisation/README.md)

This build uses OpenStreetMap (OSM) road tags as alternative training labels. The map export also uses the saved geometry to identify junctions and filter readings near roads.

## Quick start

The crawl sends previously unrequested coordinates from the raw CSV files to public Overpass servers before the car and speed filters in stage 3. Saved Overpass responses allow stages 2 and 3 to run offline.

The default command runs all three stages from the repository root.

```sh
uv run --locked python -m src.ds_building.open_street_map_data.run_osm_pipeline
```

The [runner](run_osm_pipeline.py) lists path overrides and crawl limits under `--help`. This example limits the crawl to approximately two hours.

```sh
uv run --locked python -m src.ds_building.open_street_map_data.run_osm_pipeline \
  --street-raw-dir data/molewa/raw \
  --api-radius-m 10 \
  --batch-size 50 \
  --max-minutes 120
```

## Inputs

The crawl reads unique `lat` and `lon` pairs from all CSV files in `data/molewa/raw/`. The complete build uses the same [sensor CSV columns](../manual_labels/README.md#inputs) as the manual pipeline. It does not require a ratings file.

## Stage 1. Retrieving road geometry and tags

```sh
uv run --locked python -m src.ds_building.open_street_map_data.api.run_api_crawling
```

By default, the [crawler](api/run_api_crawling.py) queries the Overpass API for roads within 10 m of each point in batches of up to 50 coordinates. It saves the response and coordinates for each successful batch. Subsequent runs skip those coordinates and retry missing batches.

The query radius, batch size, timeout and maximum number of consecutive failures are configurable. The [API settings](api/parameter_settings.py) list fallback endpoints.

| Output | Purpose |
| --- | --- |
| `data/open_street_map/label_steps/raw_api_data/payloads/*.json` | Road geometry and tags for each successful batch |
| `data/open_street_map/label_steps/raw_api_data/requested_points/*.csv` | Coordinates to skip on the next run |

## Stage 2. Matching sensor locations to OSM road objects

Several roads can fall within the search radius, especially at junctions. This step determines which road tags to assign to each sensor location.

```sh
uv run --locked python -m src.ds_building.open_street_map_data.api.run_location_label_mapping
```

The [location matcher](api/run_location_label_mapping.py) filters ways by their `highway` classification and projects their geometry into metres (ETRS89 / UTM zone 33N). It uses a 6 m limit for road matches. Ways within 0.1 m of the minimum distance vote separately on `smoothness` and `surface`. A tied vote leaves that tag unset. The location table keeps one row per coordinate pair.

The [matching settings](api/parameter_settings.py) define the eligible road types and distance limits. The matcher writes `data/open_street_map/label_steps/labeled_location_data/labeled_locations.parquet` and records ambiguous matches in `duplicates.csv` alongside it.

## Stage 3. Building label scenarios

```sh
uv run --locked python -m src.ds_building.open_street_map_data.datasets.run_osm_ds_build
```

The [dataset builder](datasets/run_osm_ds_build.py) converts the matched road tags into labels on the same scale as the passenger ratings, from 0 (good) to 2 (bad). Two `smoothness` mappings, three `surface` mappings and four [combination rules](datasets/combination_mappings.py) yield **24 scenarios**.

The crawl preserves the original sensor coordinates, so the builder can join labels to readings by matching `lat` and `lon` exactly. By default, it keeps car readings above 3 km/h. Each distinct score produces a separate row for that reading, as shown in the [worked example](../../../docs/osm-part.md#four-ways-to-combine-the-scores).

| Output | Contents |
| --- | --- |
| `data/open_street_map/label_steps/mapped_labels/osm_labels_*.parquet` | Candidate scores by location |
| `data/open_street_map/datasets/osm_dataset_*.parquet` | Sensor readings joined to candidate scores |

After a rebuild, experiments may still use [cached feature tables](../README.md#feature-tables-and-cache-reuse) from the previous datasets.
