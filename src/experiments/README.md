# Hyperparameter optimisation

[Project overview](../../README.md) · [Model evaluation](../model_building/README.md) · [Study results](../../docs/results.md) · [OpenStreetMap experiment](../../docs/osm-part.md)

Each search compares parameter settings for one model on the same test readings for each dataset and split. The [XGBoost example](../model_building/README.md#evaluating-one-configuration) covers a single configuration.

With tracking enabled, the [MLflow logger selects one trial](../model_building/README.md#which-model-is-saved) per search by mean macro F1, using mean MAE to break ties.

## Study searches

The [manual comparison](../../README.md#key-results) used `test_case="A"` and `use_all_osm=None`. Each of the three models ran 30 parameter sets on three datasets, giving 270 trials. Each cell in the comparison reports the best trial for that model and matching method.

The [supplementary comparison](../../docs/osm-part.md#search-coverage) used `test_case="B"` and `use_all_osm=False`. Each manual dataset was paired with each of the 24 OSM scenarios. Adding OSM labels improved XGBoost in only 5 of 72 comparisons. Given these limited gains, we focused on case A and did not evaluate [case C](../model_building/README.md#experiment-cases), which trains on OSM labels alone.

## Search spaces

The [shared defaults](experiment_config_defaults.py) select all eight features, ten repeated stratified splits with a 30% test fraction, and 30 parameter sets per model. The `n_parameter_sets` argument controls the search size.

| Model | Selection | Default search |
| --- | --- | --- |
| [Ridge](hp_optimisation/ridge.py) | Logarithmically spaced regularisation strengths from 1e-5 to 1e5 | 30 values of `alpha` |
| [XGBoost](hp_optimisation/xgboost.py) | Random sampling without replacement | 30 of 14,400 combinations |
| [ANN](hp_optimisation/ann.py) | Random sampling without replacement | 30 of 15,360 combinations |

XGBoost and the ANN use the [same sampler](hp_optimisation/parameter_sampling.py) with seed 42. The zero-based parameter set IDs follow the draw order and depend on the search size, parameter order and order of candidate values.

### XGBoost

| Parameter | Candidate values |
| --- | --- |
| `n_estimators` | 100, 200, 400, 800 |
| `learning_rate` | 0.03, 0.05, 0.1, 0.2 |
| `max_depth` | 3, 4, 5, 6, 8 |
| `min_child_weight` | 1, 3, 5, 10, 20 |
| `subsample` | 0.7, 0.85, 1.0 |
| `colsample_bytree` | 0.7, 0.85, 1.0 |
| `reg_lambda` | 0.5, 1.0, 5.0, 10.0 |

### ANN

The validation fraction stays fixed at 20% of the training readings. The sampler draws both learning rates. Manual training uses `finetune_learning_rate`, including when learning from scratch in case A. Only OSM training uses `pretrain_learning_rate`. Case B uses both in [successive phases](../model_building/README.md#model-training).

| Parameter | Candidate values |
| --- | --- |
| `layer_num_first_round` | 2, 4, 6, 8, 10 |
| `layer_num_second_round` | 1, 2, 3, 4 |
| `pretrain_learning_rate` | 0.0001, 0.0005, 0.001, 0.005 |
| `finetune_learning_rate` | 0.0001, 0.0005, 0.001, 0.005 |
| `batch_size` | 32, 64, 128 |
| `dropout` | 0.0, 0.1, 0.2, 0.3 |
| `weight_decay` | 0.0, 0.00001, 0.0001, 0.001 |

## Full search by model

Each command runs from the repository root and requires [both data sources](../model_building/README.md#input-data). It covers case A, then cases B and C with both OSM sample sizes. With the study datasets and default settings, each command starts 8,730 trials of ten splits each.

The commands use MLflow by default. `MLFLOW_TRACKING_URI` identifies the tracking server. Direct calls to the search functions accept `log_to_mlflow=False`. The ANN and XGBoost [model configurations](../model_building/config/model_config.py) default to CUDA.

```bash
uv run --locked python -m src.experiments.hp_optimisation.ridge
uv run --locked python -m src.experiments.hp_optimisation.xgboost
uv run --locked python -m src.experiments.hp_optimisation.ann
```

## Combined search

The [combined runner](run_all_optimisations.py) runs all three models in sequence for case A and the limited OSM samples of cases B and C. This schedule covers more cases than the study.

```sh
uv run --locked python -m src.experiments.run_all_optimisations
```

By default, the runner sends [cached manual and OSM feature tables](../ds_building/README.md#feature-tables-and-cache-reuse), including timestamps and coordinates, to one GPU worker on Ray. `RAY_ADDRESS` identifies the cluster and `MLFLOW_TRACKING_URI` the tracking server. The shared defaults control local execution and tracking.
