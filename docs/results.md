# Road condition estimates and inspection priorities

[Project overview](../README.md) · [Study methodology](methodology.md) · [OpenStreetMap experiment](osm-part.md) · [Map export](../src/data_visualisation/README.md)

## Comparing the models

All three models performed best on the [averaged dataset](../README.md#key-results) of 10,691 profiles. Each point below represents one configuration averaged over ten splits. The strongest results sit at the bottom right, where macro F1 is high and mean absolute error (MAE) is low.

<img src="figures/model-comparison.svg" width="900" alt="Across 90 configurations, XGBoost and the neural network (ANN) reach similar best scores, but the ANN scores vary more.">

**XGBoost reached a macro F1 of 0.751** with a mean absolute error of 0.272 points on the 0–2 rating scale. The neural network came close (0.742 and 0.273) and made faster batch predictions. XGBoost trained faster and performed more consistently across settings, so we [selected it for the map](../src/model_building/README.md#evaluating-one-configuration).

| Model | Device | Training per split | Inference per point |
| --- | --- | ---: | ---: |
| Ridge | CPU | 0.0052 s | 0.26 µs |
| XGBoost | GPU | 0.47 s | 2.2 µs |
| Neural network | GPU | 27 s | 0.68 µs |

Times are medians across 30 settings per model. For each setting we averaged training time over ten splits and divided batch prediction time by the number of points processed.

## Performance by rating

The biggest difference was in the least common class. Only [9.5% of profiles](methodology.md#how-matching-changes-the-dataset) were rated bad, yet XGBoost achieved an F1 of 0.739 for this class compared with 0.339 for Ridge. Both non-linear models struggled most with medium ratings.

<img src="figures/class-f1.svg" width="900" alt="Mean F1 over ten splits for each model’s best configuration. XGBoost scores 0.875 for good, 0.638 for medium and 0.739 for bad. Black ticks mark macro F1.">

## Where the scores overlap

For the inspection example we used **3,208 held-out profiles from one of the ten splits**. We [saved the XGBoost model](../src/model_building/README.md#which-model-is-saved) from the split that ranked sixth of ten by macro F1, from lowest to highest.

Each colour shows how the model scored profiles with the same passenger rating. The dashed lines mark the thresholds at 0.5 and 1.5.

<img src="figures/score-distributions.svg" width="900" alt="Predicted scores for medium ratings overlap both neighbouring classes. Many points rated bad fall just below the red threshold.">

Of the 226 points marked red, 197 were rated bad (**87% precision**). Those 197 account for 65% of the 305 points rated bad (**recall**). Of the remaining 108, the model marked 104 amber and four green.

<details>
<summary>Precision, recall and F1 for the saved split</summary>

| Rating | Precision | Recall | F1 | Reference points |
| --- | ---: | ---: | ---: | ---: |
| Good | 87.5% | 87.5% | 0.875 | 2,071 |
| Medium | 61.1% | 66.7% | 0.638 | 832 |
| Bad | 87.2% | 64.6% | 0.742 | 305 |

The model classified 2,565 of 3,208 points correctly (80.0% accuracy).

</details>

## Prioritising inspections

We assumed that an inspection team wanted to miss as few locations rated bad as possible. On the saved test split, selecting only red points captured 197 of the 305 points rated bad. Including amber raised that figure to **301 of 305** and put 35% of all test points on the list.

| Passenger rating | Flagged for inspection | Left out | Share flagged |
| --- | ---: | ---: | ---: |
| Good | 258 | 1,813 | 12% |
| Medium | 576 | 256 | 69% |
| Bad | 301 | 4 | 99% |
| **All points** | **1,135** | **2,073** | **35%** |

The wider selection also included 258 points rated good and missed 256 rated medium. Several points can lie on the same street, so leaving out 65% of points does not imply a 65% reduction in inspection time. Estimating the time saved would require a comparison of routes and inspection times with and without the shortlist.

## Reading the map

We trained and evaluated the selected XGBoost model on [averaged profiles](methodology.md#what-counts-as-one-observation), one per passenger rating. For the map, the export pipeline computes the same eight features for each individual car reading and scores it with the saved model. The map includes readings from the training drives and readings without passenger ratings.

After trimming trip ends, limiting point density and removing excluded areas, we imported the [exported CSV](../src/data_visualisation/README.md#output) into kepler.gl. Both views use the [study thresholds of 0.5 and 1.5](methodology.md#from-readings-to-features) to distinguish green (good), amber (medium) and red (bad). The screenshots retain the German field names from the study.

### Area overview

Here kepler.gl averages the **predicted scores** of nearby readings after inference. The highlighted group contains five readings with a mean score of 0.2904, so it appears green.

![Leipzig overview in kepler.gl with a 1 km scale bar. Each dot represents a group of nearby readings coloured by their mean predicted score.](figures/map-overview.png)

### Individual readings

Zooming in reveals local peaks that the mean can hide. The selected reading has a score (*Kontinuierliches Label*) of 0.29 and a class (*Diskretes Label*) of 0, or good.

![Street-level view of Leipzig in kepler.gl with a 200 m scale bar. Individual predictions show both isolated red points and a cluster of red points in the lower right.](figures/map-detail.png)
