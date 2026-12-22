# Preparing road-quality predictions for kepler.gl

[Project overview](../../README.md) · [Reading the map](../../docs/results.md#reading-the-map) · [OSM dataset build](../ds_building/open_street_map_data/README.md)

The export applies the selected XGBoost model to individual car readings and writes two CSV files for kepler.gl. The model estimates road condition from sensor features. OpenStreetMap geometry helps identify junctions and filter readings near roads.

```sh
uv run --locked python -m src.data_visualisation
```

The command runs from the repository root. The original recordings, exclusion polygons and trained model are local inputs. [config.py](config.py) defines the default paths and filter settings. The `--help` option lists them without loading data.

## Steps

1. **Trim trips at junctions.** Trip endpoints can reveal homes, workplaces or other stops along a route. Removing every point near a trip end would leave a visible gap. Trimming each trip at its first and last eligible junction preserves readings from other journeys on the same streets.
2. **Filter readings.** In this example, the filters keep car readings above 3 km/h, within 30 km of Leipzig’s market square and within 6 m of a road open to cars.
3. **Limit point density.** The pipeline samples one reading per 10 m grid cell to reduce the influence of slow traffic and repeated journeys. It then removes points in excluded areas.
4. **Predict road condition.** XGBoost scores each remaining reading. The pipeline rounds the score to three decimal places before applying the thresholds of 0.5 and 1.5.

## Inputs

- **Sensor readings.** The [reader](readings.py) uses the [sensor CSV columns](../ds_building/manual_labels/README.md#inputs) and `deviceHash` to distinguish trips by device.
- **Road geometry.** [Stages 1 and 2 of the OSM build](../ds_building/open_street_map_data/README.md#stage-1-retrieving-road-geometry-and-tags) supply the Overpass responses and road distances. The export does not need OSM training labels.
- **Excluded areas.** A local GeoJSON file defines sensitive areas to omit. The polygons themselves can reveal private locations, so the file stays under the Git-ignored `data/` directory. A missing file stops the export.
- **Model.** The [selected MLflow package](../model_building/README.md#which-model-is-saved) supplies `model.ubj` for predictions and `extra_files/reproducibility.json` for the trial ID.

## Output

The export writes `road_quality_points_en.csv` and `road_quality_points_de.csv` to `data/data_visualisation/output/`. Both contain the same readings with English or German column names. The accompanying `road_quality_points_summary.json` records the trial ID, settings and row counts after each filter.

| English column | German column | Meaning |
| --- | --- | --- |
| `date` | `Datum` | Day of recording |
| `latitude`, `longitude` | `Breitengrad`, `Längengrad` | Position rounded to five decimal places |
| `label_continuous` | `Kontinuierliches Label` | Predicted score |
| `label_discrete` | `Diskretes Label` | Good (0), medium (1) or bad (2) |

The CSVs omit device identifiers and times of day. Dates and precise locations remain, so routes may still be recognisable. The map includes readings from the training drives. The [held-out evaluation](../model_building/README.md#model-evaluation) measures performance on test profiles.
