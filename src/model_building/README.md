# Training and evaluating road condition models

[Study methodology](../../docs/methodology.md) · [Results](../../docs/results.md) · [Hyperparameter searches](../experiments/README.md) · [OpenStreetMap experiment](../../docs/osm-part.md)

[`run_experiment`](model_evaluation_pipeline.py) evaluates one set of model parameters on each eligible dataset. It fits a fresh regressor on each split and returns a summary for each dataset combination. The test set always consists of passenger ratings.

## Input data

All cases use [manual datasets](../ds_building/manual_labels/README.md) from `data/molewa/datasets/`. Cases B and C also use [OSM datasets](../ds_building/open_street_map_data/README.md) from `data/open_street_map/datasets/`.

The [loader](data/data_loader.py) reads labelled Parquet files recursively. Each row needs `timestamp`, `longitude` and `latitude` (or `lon` and `lat`), `vibration_x`, `vibration_y`, `vibration_z`, `speed` and `label`. It converts good, medium and bad to 0, 1 and 2 and preserves numeric scores, including fractional OSM labels.

The loader keeps speeds above 3 km/h and [calculates four additional features](../../docs/methodology.md#from-readings-to-features). It reuses [cached feature tables](../ds_building/README.md#feature-tables-and-cache-reuse) only when caching is enabled and both source folders contain Parquet files. Manual-only builds require the labelled files on every run.

## Evaluating one configuration

The [example walkthrough](../../examples/README.md#evaluating-xgboost) evaluates XGBoost on synthetic data using all eight features and the hyperparameters selected for the [Leipzig map](../../docs/results.md#reading-the-map).

The following command runs a separate [neural network example](model_evaluation_pipeline.py) on the manual datasets. It uses only the three acceleration components and speed. The example defaults to CUDA. For CPU training, `ANNModelConfig` in `example()` accepts `device="cpu"`.

```sh
uv run --locked python -m src.model_building.model_evaluation_pipeline
```

## Experiment cases

The [case builder](data/data_test_cases.py) evaluates each manual dataset separately. In B and C it pairs each one with each OSM scenario. With three manual datasets and 24 scenarios, one parameter set produces three trials in A and 72 in each of B and C for a given sample size.

| `case_type` | Ridge and XGBoost training | Neural network training |
| --- | --- | --- |
| A | Manual ratings only | Learns from scratch on manual ratings. |
| B | Manual and sampled OSM rows pooled together | Pretrains on OSM scores, freezes the feature extractor and fits a new regression head on manual ratings. |
| C | Sampled OSM rows only | Trains on OSM scores and keeps the original regression head. |

Case A uses `all_osm_data=None`. In B and C, `False` requests as many OSM rows as there are manual training rows. `True` requests the full OSM dataset. Both requests depend on [class availability](../../docs/osm-part.md#sampling-the-training-rows). In C the manual training labels still determine the target class proportions.

## Data splitting

The [splitter](data/data_split.py) groups rows by timestamp, longitude and latitude. It stratifies groups by their most frequent class and uses seeds 0 to 9 for the ten default splits. The test fraction applies to groups, so [test row counts vary](../../docs/methodology.md#how-matching-changes-the-dataset). For the same manual dataset and seed, A, B and C share a test set.

Before sampling OSM rows, the splitter excludes keys present in the manual test set. For averaged profiles the key uses the averaged timestamp and coordinates. The comparison only checks these stored values.

## Model training

The [model builder](models/model_build.py) fits a `StandardScaler` followed by Ridge for `model="Linear"`. XGBoost fits trees directly to the feature values using squared error.

The [neural network](models/models_ann.py) standardises inputs using the first training source. In case B, it reuses the scaler fitted during OSM pretraining when it trains on manual ratings. By default, the network reserves 20% of training groups for validation. Shared readings follow the manual validation split. OSM-only readings are sampled separately.

Each ANN phase uses Adam and monitors validation mean squared error. Training stops after 15 epochs without an improvement greater than 0.0001 and restores the best weights. The [default limits](config/model_config.py) are 100 epochs for OSM pretraining and 200 for manual training.

## Model evaluation

[`evaluate_model`](models/model_build.py) measures prediction error on continuous scores and converts both predictions and ratings to [three classes](features/features.py) at 0.5 and 1.5 for F1.

| Returned metric | Meaning |
| --- | --- |
| `mae` | Mean absolute error in rating points. |
| `f1_good`, `f1_medium`, `f1_bad` | F1 per class. A missing or unpredicted class scores zero. |
| `f1_macro` | Arithmetic mean of the three class scores. |
| `train_time_s` | Seconds spent fitting the model. |
| `inference_time_ms_per_sample` | Batch prediction time in milliseconds divided by the number of test rows. |
| `inference_n_samples` | Number of timed predictions. |

[`get_final_performance()`](models/metrics.py) returns means and standard deviations across splits. Each split has equal weight for model quality and training time. Mean inference time is weighted by the number of predictions, and the reported sample count is the total across splits.

## Which model is saved?

With MLflow tracking enabled, the optimisation scripts create one parent run per search. Each trial evaluates one parameter set on one dataset combination across all cross-validation splits.

Within a search, `parameter_set_id` groups trials that use the same settings across datasets. For example, filtering a Ridge search by `parameter_set_id=0` shows how the first regularisation strength performed on each dataset. Each trial has its own `trial_number`.

1. **Trial selection.** The [MLflow logger](logging/mlflow_logging.py) selects the trial with the highest mean macro F1 across splits. Lower mean MAE breaks ties. If both metrics tie, the earlier trial wins.
2. **Model selection.** Each cross-validation split in the winning trial produced a separate fitted model. The evaluation pipeline ranks these models from worst to best by macro F1, with lower MAE ranking higher in a tie. MLflow saves the upper median model as `best_model`, sixth of ten in the study.

The study reports mean scores across all ten splits. The saved model comes from a single split selected by macro F1, so its scores can differ from those means. For the bad class, XGBoost achieved a mean F1 of 0.739 and [0.742 on the saved split](../../docs/results.md#where-the-scores-overlap).
