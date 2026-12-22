# Road Quality Measurement Pipeline

**Which streets should a road maintenance team inspect first?**

Detailed road surveys require trained staff and specialist equipment, and years can pass between them. In Leipzig, Germany, we explored whether smartphone measurements could help flag stretches of road worth a closer look in the meantime. Municipal vehicles could collect these readings on journeys they already make.

The same uneven patch can produce different vibrations depending on speed, suspension and how the phone is mounted. We trained three regression models to estimate a passenger’s rating from acceleration and speed, then mapped the predictions in kepler.gl.

![Illustration of vibrations over an increasingly uneven surface. A score of 1.2 falls in the amber band between 0.5 and 1.5.](docs/figures/road-condition-scale.png)

We used three ratings to describe road condition. **Good** means no obvious cause for concern, **medium** suggests monitoring and **bad** flags a site for closer inspection. The model estimates a continuous score. A prediction of 1.2, for example, falls in the amber **medium** band.

[Study methodology](docs/methodology.md) · [Study results](docs/results.md) · [Getting started](#getting-started) · [Example walkthrough](examples/README.md) · [Repository structure](#repository-structure)

## Key results

All three models performed best when we averaged the sensor readings matched to each passenger rating. **XGBoost achieved a mean macro F1 of 0.751** and a mean absolute error of 0.272 points on the 0–2 rating scale.

| How the training rows were built | Dataset rows | Ridge | XGBoost | Neural network |
| --- | ---: | ---: | ---: | ---: |
| One row per reading–rating pair | 19,777 | 0.459 | 0.680 | 0.677 |
| Average readings for each rating | 10,691 | 0.565 | **0.751** | 0.742 |
| Most frequent nearby rating for each reading | 10,556 | 0.509 | 0.715 | 0.711 |

For each model and dataset, we tried 30 settings. We used the [same ten stratified 70/30 splits](docs/methodology.md#training-and-evaluation) to select the best setting and report its mean macro F1. Macro F1 gives each rating equal weight.

**What would this mean for an inspection team?** On the [saved test split](docs/results.md#where-the-scores-overlap), the passenger rated 305 profiles as bad. XGBoost flagged 197 of them in red. [Including amber](docs/results.md#prioritising-inspections) raised that count to **301 of 305**. The team could focus its initial review on 1,135 of 3,208 profiles (35%) and defer the remaining **2,073 (65%)**.

**Could road maps supplement passenger ratings?** OpenStreetMap (OSM) records road surface materials and smoothness. We tested [24 ways of using these tags as additional training labels](docs/osm-part.md). Only two improved XGBoost on averaged profiles, with a maximum gain of 0.002 macro F1. We therefore kept the model trained on passenger ratings alone.

## Data collection and pipeline

On two survey drives covering about 185 km, we used the Road Quality Tracker Android app on two phones. A passenger rated the road on a separate phone so that tapping the screen would leave the sensor readings undisturbed.

![Two phones record sensor readings and passenger ratings for training. On later drives, a single phone supplies readings for predictions and mapping.](docs/figures/system-overview.png)

The pipeline [matches sensor readings to passenger ratings](docs/methodology.md#matching-the-two-recordings) by time and location and writes the labelled datasets to Parquet. The study used all [eight features](docs/methodology.md#from-readings-to-features) for each model. Individual experiments can use a subset.

For the [Leipzig map](docs/results.md#reading-the-map), the selected model scores individual readings without passenger ratings. The [map export](src/data_visualisation/README.md#inputs) uses OSM road geometry to identify junctions and filter out readings too far from a road.

## Getting started

**[From 30 sensor readings to an XGBoost model](examples/README.md)** walks through the manual pipeline with synthetic data. The example runs on a CPU without OpenStreetMap data or an MLflow server.

The following commands install the locked dependencies and run the test suite from the repository root using Python 3.10 and `uv`.

```sh
uv sync --locked
uv run --locked python -m unittest discover -s tests
```

The repository includes map screenshots. The original recordings, trained model and map CSV files are excluded.

## Repository structure

| Directory | Purpose |
| --- | --- |
| [src/ds_building](src/ds_building/README.md) | Builds labelled datasets by matching sensor readings to [passenger ratings](src/ds_building/manual_labels/README.md) or [OSM road tags](src/ds_building/open_street_map_data/README.md). |
| [src/data_augmentation](src/data_augmentation/) | Generates [augmented points](src/ds_building/README.md#optional-data-augmentation) for the manual datasets. |
| [src/model_building](src/model_building/README.md) | Computes and caches features, splits the data, trains models and evaluates predictions. |
| [src/experiments](src/experiments/README.md) | Runs hyperparameter searches locally or on Ray and tracks trials in MLflow. |
| [src/data_visualisation](src/data_visualisation/README.md) | Filters car readings, applies the selected model and exports predictions for kepler.gl. |
| [tests](tests/) | Checks individual processing steps and [end-to-end pipeline results](tests/test_pipeline.py) against expected outcomes using synthetic data. |

## Limitations

The models learn to reproduce the judgements of the people who label the data. When several people rate roads, they need clear, shared criteria for distinguishing good, medium and bad conditions.

The splits held out readings from the same collection, so performance on unfamiliar roads, vehicles and devices remains untested. The map illustrates where to inspect. A specialist still needs to assess the site and decide whether repairs are necessary.
