# Can OpenStreetMap tags improve road condition estimates?

[Project overview](../README.md) · [Manual study](results.md) · [OSM dataset build](../src/ds_building/open_street_map_data/README.md) · [Model evaluation](../src/model_building/README.md)

A passenger can rate only the stretches of road they travel along. Could existing OpenStreetMap (OSM) tags give us useful training labels for other journeys?

We tried 24 ways of converting road tags into scores. On the averaged profiles, **22 of the 24 scenarios scored below the manual XGBoost baseline**. The best raised mean macro F1 from 0.751 to 0.753. We kept the manually trained model for the [Leipzig map](results.md#reading-the-map).

## From road tags to training labels

For each distinct GPS position in the sensor recordings, we [queried the Overpass API](../src/ds_building/open_street_map_data/README.md#stage-1-retrieving-road-geometry-and-tags) for nearby roads. The [location matcher](../src/ds_building/open_street_map_data/README.md#stage-2-matching-sensor-locations-to-osm-road-objects) linked each position to a road where possible. We used two tags that could help explain the vibrations recorded by the phone.

The `smoothness` tag describes how easily vehicles can travel along a road. The `surface` tag identifies the material, which can affect the ride even on a well-maintained road. For example, paving stones can cause more vibration than smooth asphalt. Neither tag directly captures a passenger’s experience, so we treated them as *weak labels*.

We converted the tags into training targets on the manual rating scale from 0 (good) to 2 (bad). The model inputs remained the [eight sensor features](methodology.md#from-readings-to-features).

### Two smoothness mappings and three surface mappings

Both `smoothness` mappings score `excellent` and `good` as 0 and the supported rougher grades from `bad` onwards as 2. They differ on `intermediate`, which receives 1 in `sm1` and 1.5 in `sm2`.

For `surface`, we tried finer scores, half steps and alternative labels for the same material. Three examples illustrate the [full mapping tables](../src/ds_building/open_street_map_data/datasets/mapping_strategy.py).

| Material | `surf1` | `surf2` | `surf3` candidates |
| --- | ---: | ---: | --- |
| `asphalt` | 0.3 | 0.5 | 0 and 1 |
| `concrete` | 1.2 | 1.5 | 1 and 2 |
| `sett` | 1.8 | 1.5 | 1 and 2 |

### Four ways to combine the scores

A road tagged `smoothness=intermediate` and `surface=asphalt` scores 1 under `sm1` and 0.3 under `surf1`. The [combination rule](../src/ds_building/open_street_map_data/datasets/combination_mappings.py) determines which scores become training targets.

| Rule | How it uses the tags | Example target |
| --- | --- | --- |
| `c1` | Prefers the smoothness score. | 1 |
| `c2` | Prefers the surface score. | 0.3 |
| `c3` | Averages the available scores. | 0.65 |
| `c4` | Keeps a separate row for each distinct score. | Two rows, 1 and 0.3 |

Missing or unrecognised tags have no score. If only one score is available, all four rules use it. With no score, the [dataset builder](../src/ds_building/open_street_map_data/datasets/run_osm_ds_build.py) omits the location from training.

For `surf3`, the builder applies the rule to each surface candidate and removes duplicate labels at the same location. In the example above, `sm1_surf3_c3` produces two targets, 0.5 and 1. Each combination of mappings and rule produces a separate dataset, giving **2 × 3 × 4 = 24 scenarios**.

## Comparing the training strategies

![Case A uses manual ratings. In case B, Ridge and XGBoost pool manual and OSM rows. The ANN learns from OSM scores first, then trains a new head on manual ratings with the base network frozen.](figures/training-strategies.png)

For each split, cases A and B shared the same held-out manual test set.

### Sampling the training rows

The [splitter](../src/model_building/data/data_split.py) first removes OSM rows whose timestamp and coordinates match a manual test row. For averaged profiles, this check uses the stored averages.

We requested one OSM row per manual training row and matched the manual class proportions. The sampler groups scores using the 0.5 and 1.5 thresholds but keeps the original numeric targets for regression. It samples without replacement, so the scarcest class limits the size of the whole sample.

### Search coverage

In case B we evaluated 2,160 configurations per model for Ridge and XGBoost (24 scenarios × 3 manual datasets × 30 settings). Each configuration covered [ten splits](methodology.md#training-and-evaluation).

We focus on XGBoost because it led the [manual comparison](../README.md#key-results).

## XGBoost results

For each matching method we compared the best mean macro F1 among 30 manual settings with the best of 30 settings in each OSM scenario. The two searches could select different hyperparameters.

| Manual method | Manual only | Best with OSM | Scenarios above baseline |
| --- | ---: | ---: | ---: |
| `single` | 0.680 | 0.682 | 1 of 24 |
| `average` | 0.751 | 0.753 | 2 of 24 |
| `mostfrequent` | 0.715 | 0.718 | 2 of 24 |

The same scenario, `sm1_surf2_c2`, came first for all three methods. On averaged profiles, only `sm2_surf2_c2` also exceeded the manual baseline. Both gave priority to the half-step surface scores.

The heatmap shows the change in macro F1 for each scenario, calculated before rounding. Positive values favour the combined training set. The columns correspond to `single`, `average` and `mostfrequent`.

<img src="figures/osm-comparison.svg" width="900" alt="XGBoost scores fell in 67 of 72 comparisons. The five gains were between 0.001 and 0.003 macro F1 after rounding.">

Adding OSM labels improved macro F1 in only 5 of 72 comparisons. Even the largest gain was just 0.003 after rounding. We therefore based the main results on models trained solely on passenger ratings.
