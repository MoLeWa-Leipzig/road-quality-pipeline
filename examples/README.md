# From 30 sensor readings to an XGBoost model

The manual pipeline matches sensor readings from a synthetic drive to passenger ratings, builds three labelled datasets and evaluates XGBoost on each one.

The commands run from the repository root with Python 3.10 and `uv`. Once the dependencies are installed, the example runs offline without OpenStreetMap data or an MLflow server.

```sh
uv sync --locked
```

## The synthetic drive

The example adapts the [pipeline test](../tests/test_pipeline.py) to simulate a car speeding up and slowing down. Each file contains 15 readings taken one second apart. Speeds range from 23.1 to 34.2 km/h in [first.csv](raw/first.csv) and from 30.8 to 46.1 km/h in [second.csv](raw/second.csv).

The ratings in [labels.csv](labels.csv) share the same timestamps and positions as the readings. Neighbouring points are more than 5 m apart, so each rating matches exactly one reading.

## Building the labelled datasets

```sh
uv run --locked python -m src.ds_building.manual_labels.run_manual_ds_build \
  --street-path examples/raw \
  --labels-path examples/labels.csv \
  --output-dir data/example/datasets
```

The build writes three Parquet files under `data/example/datasets/`. With one match per rating, all three [matching methods](../src/ds_building/manual_labels/README.md) (`single`, `average` and `mostfrequent`) produce the same 30 observations.

## Evaluating XGBoost

The [example script](run_xgboost.py) uses all eight features and the hyperparameters selected for the [Leipzig map](../docs/results.md#reading-the-map). It runs the [evaluation pipeline](../src/model_building/model_evaluation_pipeline.py) on each dataset.

```sh
uv run --locked python -m examples.run_xgboost
```

## Reading the output

The feature tables in `data/example/features/manual/` contain the numeric targets and the features calculated from the sensor readings. In these three rows from `first.csv`, the last two vibration magnitudes are almost identical despite the different speeds and ratings.

| Time | Speed (km/h) | `vibration_magnitude` (m/s²) | Rating | Target |
| --- | ---: | ---: | --- | ---: |
| 00:00:02 | 28.5 | 0.211 | good | 0 |
| 00:00:06 | 33.8 | 0.734 | medium | 1 |
| 00:00:10 | 23.8 | 0.733 | bad | 2 |

The script reports the mean and standard deviation of macro F1 across ten splits for each matching method. All three give the same result here (about 0.796 mean macro F1 and 0.143 standard deviation) because the matches are identical. These scores apply only to the synthetic drive.
