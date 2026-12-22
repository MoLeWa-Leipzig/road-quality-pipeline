# Study methodology

[Project overview](../README.md) · [Study results](results.md) · [OpenStreetMap experiment](osm-part.md) · [Dataset build guide](../src/ds_building/README.md)

## Recording the reference drives

We chose routes in Leipzig that covered all three road conditions. Over 185 km in 5½ hours, one phone recorded acceleration, speed and position. A passenger updated the rating on a second phone whenever the road condition changed.

The app saved the current rating at successive positions, producing 15,463 records across two drives. The pipeline converts the [CSV labels](../src/ds_building/manual_labels/README.md#inputs) to ordered scores of 0 for `good`, 1 for `medium` and 2 for `bad`.

## Matching the two recordings

Even in the same car, the two phones reported slightly different positions. The median separation of simultaneous GPS readings was about 2 m, and 90% were within about 4.1 m. We allowed a **5 m radius** and a **time difference of up to 60 seconds** in either direction. The time limit reduces matches to other passes along the same road.

We kept car readings above 3 km/h to remove stationary observations while retaining slow travel over damaged surfaces. Of 79,541 car readings, 10,556 had at least one matching rating.

### What counts as one observation?

Panel **a** shows how the distance and time limits determine which readings match a passenger rating. A reading can match several ratings and vice versa. We compared three ways of turning these matches into labelled observations, shown in panel **b**.

![Ratings L1, L2 and L3 match readings S1, S2 and S3 in five pairs. S2 matches all three ratings, one good and two medium.](figures/matching-methods.png)

Reading **S2** matches all three ratings. In `single` it appears three times. In `average` it contributes to three profiles, one per rating. In `mostfrequent` it appears once with the majority rating, `medium`. The [dataset guide](../src/ds_building/manual_labels/README.md#matching-and-output-rows) explains the averaging and tie-breaking rules.

### How matching changes the dataset

| Method | Rows | Good | Medium | Bad | Mean test rows per split |
| --- | ---: | ---: | ---: | ---: | ---: |
| `single` | 19,777 | 59.3% | 25.8% | 14.8% | 5,935 |
| `average` | 10,691 | 64.7% | 25.8% | 9.5% | 3,209 |
| `mostfrequent` | 10,556 | 64.8% | 25.7% | 9.5% | 3,167 |

Counting every pair gives more weight to readings with many matches. On the same drives, the share of rows rated bad rises from 9.5% to 14.8% in `single`. Test sizes are rounded means over ten splits.

## From readings to features

The models use eight inputs. Time and position serve matching, grouping and mapping.

| Inputs | Calculation |
| --- | --- |
| Three acceleration components and speed | The recorded or averaged values for the row, in m/s² and km/h respectively. |
| Vibration magnitude | Length of the three-axis acceleration vector minus 9.813 m/s² for gravity, with negative values clipped to zero. |
| Three speed-adjusted scores | Vibration magnitude divided by the square root of speed, speed or speed squared. |

Training and map inference share the [same feature calculations](../src/model_building/features/features.py). We used regression to reflect the order of the ratings. For a road rated bad (2), a prediction of 0 is twice as far off as a prediction of 1. For class metrics, scores below 0.5 count as good, scores from 0.5 up to but excluding 1.5 as medium, and scores of 1.5 or above as bad.

## Training and evaluation

For each of the three datasets we tried [30 settings per model](../src/experiments/README.md#search-spaces), giving 270 configurations. We evaluated each one on ten stratified splits, holding out 30% of the reading groups each time.

![Illustrative example of ten train–test splits. Each row represents one run and the dark blocks show the test groups in each class.](figures/repeated-splits.png)

Each row in the illustration shows a fresh split. A group can appear in the test set in several runs. The [splitter](../src/model_building/data/data_split.py) groups rows by their stored timestamp, longitude and latitude. In `single`, all three copies of S2 stay together. In `average`, the group key uses the mean time and position of each profile.

We used the same ten splits to [select configurations](../src/model_building/README.md#which-model-is-saved) and report performance. We ranked settings by mean macro F1, breaking ties with lower mean absolute error. A separate experiment tested whether adding OpenStreetMap labels improved predictions on the same manual test sets.
