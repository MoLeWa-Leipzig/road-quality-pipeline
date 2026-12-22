# Matching manual ratings to car readings

[Dataset builds](../README.md) · [Why these matching rules?](../../../docs/methodology.md#matching-the-two-recordings) · [Model comparison](../../../README.md#key-results)

This build joins two independent recordings from the same car. Each passenger rating can match several sensor readings and each reading can match several ratings. The runner writes a separate dataset for each way of resolving those matches.

## Inputs

| CSV directory | Required columns |
| --- | --- |
| `data/molewa/raw/` | `timestamp`, `lat`, `lon`, `vehicleType`, `speed`, `vibration_x`, `vibration_y`, `vibration_z` |
| `data/molewa/labels/` | `timestamp`, `lat`, `lon`, `label` |

Both files use ISO 8601 timestamps on the same time basis and coordinates in degrees. The sensor file records speed in km/h and acceleration in m/s². The study used `Car` and the ratings `good`, `medium` and `bad`. Each input path accepts a CSV file or a directory of CSV files.

## Building all three variants

The [runner](run_manual_ds_build.py) reads both inputs once and writes all three variants. The command below uses the default paths relative to the repository root.

```sh
uv run --locked python -m src.ds_building.manual_labels.run_manual_ds_build \
  --labels-path data/molewa/labels \
  --street-path data/molewa/raw \
  --output-dir data/molewa/datasets
```

## Matching and output rows

The study defaults keep car readings above 3 km/h. A [bounding box](utils.py) narrows the candidates before the exact geodesic distance check. A pair qualifies when the points are at most 5 m apart and their timestamps differ by at most 60 seconds. Unmatched records produce no rows.

| Output directory | Procedure | One output row |
| --- | --- | --- |
| [labels_first](labels_first.py) | `single` | One valid pair, preserving the original reading and the matched rating. |
| [labels_first](labels_first.py) | `average` | One matched rating with the mean acceleration components, speed, position and timestamp of its readings. |
| [street_first](street_first.py) | `mostfrequent` | One original reading with its most frequent matching rating. The nearest rating among tied classes decides a tie. |

All three Parquet files contain `vibration_x`, `vibration_y`, `vibration_z`, `speed`, `label`, `lon`, `lat` and `timestamp`. The filename records the radius, procedure, time window and vehicle type. For example, the averaged dataset is written to

```text
data/molewa/datasets/labels_first/manual_dataset_radius5_mappingprocedureaverage_timewindow60s_vehicletypeCar.parquet
```

For a single variant, `run_pipeline` accepts a `ManualLabelsConfig`. Its `mapping_type` and `mapping_procedure` correspond to the directory and procedure in the table. The configuration also exposes `radius`, `time_window_s`, `vehicle_type` and `speed_threshold`.
