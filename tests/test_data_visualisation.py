# Copyright 2026 Universität Leipzig
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Trip filtering, inference and CSV preparation for kepler.gl."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.data_visualisation import config
from src.data_visualisation.__main__ import parse_args
from src.data_visualisation.area import on_car_roads, outside_excluded_areas, within_radius
from src.data_visualisation.inference import add_labels
from src.data_visualisation.junctions import load_junctions
from src.data_visualisation.pipeline import build_visualisation_sample, write_sample
from src.data_visualisation.privacy import anonymise, cut_at_junctions, thin_to_single_pass, trip_ids

LAT0, LON0 = config.LEIPZIG_MARKET_SQUARE
STEP_LAT = 100 / 111_195   # about 100 m northwards


def _readings(device: str, start: str, n: int, lat0: float = LAT0, lon0: float = LON0) -> pd.DataFrame:
    """``n`` readings one second apart, driving north in 100 m steps."""
    return pd.DataFrame({
        "device": device, "timestamp": pd.date_range(start, periods=n, freq="1s"),
        "latitude": lat0 + STEP_LAT * np.arange(n), "longitude": lon0,
        "vibration_x": 1.0, "vibration_y": 2.0, "vibration_z": 10.0, "speed": 30.0,
    })


def _junctions_at(df: pd.DataFrame, rows: list[int]) -> np.ndarray:
    """Junctions at the positions of the given rows of ``df``."""
    return df.loc[rows, ["latitude", "longitude"]].to_numpy()


def _way(way_id: int, highway: str, points: list[tuple[float, float]]) -> dict:
    """One OSM way as returned by Overpass with ``out tags geom``."""
    return {"type": "way", "id": way_id, "tags": {"highway": highway},
            "geometry": [{"lat": lat, "lon": lon} for lat, lon in points]}


def _box(lat_min: float, lat_max: float, lon_min: float = LON0 - 0.001, lon_max: float = LON0 + 0.001) -> dict:
    """A GeoJSON polygon feature for a latitude/longitude rectangle."""
    ring = [[lon_min, lat_min], [lon_max, lat_min], [lon_max, lat_max], [lon_min, lat_max], [lon_min, lat_min]]
    return {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [ring]}}


def _write_areas(path: Path, features: list[dict]) -> Path:
    """Write ``features`` as the GeoJSON FeatureCollection of excluded areas and return ``path``."""
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return path


class AreaTest(unittest.TestCase):
    def test_radius_in_kilometres_filters_by_distance_from_centre(self):
        """Catch unit errors between the map radius in kilometres and the distance in metres."""
        # 0.01 degrees of latitude spans about 1.112 km.
        point = _readings("a", "2025-07-01", 1, lat0=LAT0 + 0.01)
        self.assertTrue(within_radius(point, LAT0, LON0, radius_km=1.11).empty)
        self.assertEqual(len(within_radius(point, LAT0, LON0, radius_km=1.12)), 1)

    def test_on_car_roads_keeps_only_listed_locations_within_the_distance(self):
        """Require a known road match and honour a tighter distance limit for the map."""
        df = _readings("a", "2025-07-01 10:00:00", 3)
        roads = pd.DataFrame({"lat": df["latitude"][:2], "lon": df["longitude"][:2], "distance": [1.0, 5.0]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labeled_locations.parquet"
            roads.to_parquet(path)
            self.assertEqual(on_car_roads(df, path, max_distance_m=6).index.tolist(), [0, 1])
            self.assertEqual(on_car_roads(df, path, max_distance_m=4).index.tolist(), [0])

    def test_outside_excluded_areas_drops_readings_inside_or_on_the_border_of_a_polygon(self):
        """Protect readings on the boundary of an excluded area as well as those inside it."""
        df = _readings("a", "2025-07-01 10:00:00", 3)
        lat = df["latitude"]
        with tempfile.TemporaryDirectory() as tmp:
            areas = _write_areas(Path(tmp) / "excluded_areas.geojson",
                                 [_box(lat[1] - STEP_LAT / 4, lat[1] + STEP_LAT / 4),   # around reading 1
                                  _box(lat[2], lat[2] + STEP_LAT / 4)])                 # reading 2 on the border
            self.assertEqual(outside_excluded_areas(df, areas).index.tolist(), [0])

    def test_excluded_areas_file_is_required_and_may_be_empty(self):
        """Stop on a missing exclusion file while allowing an explicitly empty collection."""
        df = _readings("a", "2025-07-01 10:00:00", 3)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                outside_excluded_areas(df, Path(tmp) / "excluded_areas.geojson")
            areas = _write_areas(Path(tmp) / "excluded_areas.geojson", [])
            self.assertEqual(len(outside_excluded_areas(df, areas)), 3)

    def test_config_rejects_a_road_distance_beyond_the_osm_limit(self):
        """Reject a road distance beyond the limit used to collect the stored matches."""
        with self.assertRaises(ValueError):
            config.SampleConfig(max_road_distance_m=10)


class JunctionTest(unittest.TestCase):
    def test_junctions_are_points_with_three_street_arms(self):
        """Avoid false trip boundaries caused by driveways, road continuations or duplicate ways."""
        a, b, c, d, e, f = [(LAT0 + i * STEP_LAT, LON0) for i in range(6)]
        ways = [_way(1, "residential", [a, b, c]), _way(2, "residential", [b, d]),   # T-junction at b
                _way(3, "residential", [c, e]),                                       # way 1 continues at c
                _way(4, "service", [c, f])]                                           # driveway at c
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "batch_1.json").write_text(json.dumps({"points": [], "elements": ways}))
            (Path(tmp) / "batch_2.json").write_text(json.dumps({"points": [], "elements": [ways[2]]}))   # repeated
            self.assertEqual(load_junctions(Path(tmp)).tolist(), [list(b)])


class TripCutTest(unittest.TestCase):
    def test_trip_ids_start_a_new_trip_per_device_and_after_a_long_pause(self):
        """Keep a pause of exactly five minutes in one trip and split longer gaps or device changes."""
        a = _readings("a", "2025-07-01 10:00:00", 1)
        same_trip = _readings("a", "2025-07-01 10:05:00", 1)
        later = _readings("a", "2025-07-01 10:10:01", 1)
        b = _readings("b", "2025-07-01 10:00:00", 1)
        df = pd.concat([a, same_trip, later, b], ignore_index=True)
        ids = trip_ids(df, gap_s=300)
        self.assertEqual(ids.iloc[0], ids.iloc[1])
        self.assertEqual(ids.nunique(), 3)

    def test_cut_keeps_the_first_and_last_junction_far_enough_from_trip_ends(self):
        """Move the cut inwards when a junction lies too close to a trip endpoint."""
        trip = _readings("a", "2025-07-01 10:00:00", 31)
        junctions = _junctions_at(trip, [1, 3, 27, 29])
        for minimum, expected in [(50, range(1, 30)), (150, range(3, 28))]:
            with self.subTest(min_m=minimum):
                kept = cut_at_junctions(trip, junctions, min_m=minimum, snap_m=10, gap_s=300)
                self.assertEqual(kept.index.tolist(), list(expected))

    def test_cut_drops_trips_that_pass_no_junction(self):
        """Omit the entire trip if no junction can be used to trim its endpoints."""
        trip = _readings("a", "2025-07-01 10:00:00", 31)
        kept = cut_at_junctions(trip, np.array([[LAT0 + 1.0, LON0]]), min_m=50, snap_m=10, gap_s=300)
        self.assertTrue(kept.empty)

    def test_cut_keeps_other_trips_passing_a_trip_start(self):
        """Trim each trip independently to avoid creating a visible gap around a trip origin."""
        home_trip = _readings("a", "2025-07-01 10:00:00", 31)
        passing = _readings("b", "2025-07-02 10:00:00", 31, lat0=LAT0 - 15 * STEP_LAT)   # passes the start of "a"
        df = pd.concat([home_trip, passing], ignore_index=True)
        kept = cut_at_junctions(df, _junctions_at(df, [1, 29, 32, 60]), min_m=50, snap_m=10, gap_s=300)
        self.assertNotIn(0, kept.index)    # start of "a"
        self.assertIn(46, kept.index)      # "b" at the same place


class PublishTest(unittest.TestCase):
    def test_thinning_keeps_one_reading_per_cell(self):
        """Limit local density even when GPS jitter gives repeated visits different coordinates."""
        stacked = _readings("a", "2025-07-01 10:00:00", 5)
        # Five distinct points within the same 10 m cell at the test location.
        stacked["latitude"] = LAT0 + np.arange(5) * 0.000004
        apart = _readings("a", "2025-07-01 10:01:00", 3).iloc[1:]
        df = pd.concat([stacked, apart], ignore_index=True)
        kept = thin_to_single_pass(df, cell_m=10, rng=np.random.default_rng(0))
        self.assertEqual(len(kept), 3)
        self.assertTrue({5, 6} <= set(kept.index))

    def test_anonymise_keeps_only_date_rounded_position_and_labels_in_sorted_order(self):
        """Exclude device and time-of-day details and limit the precision of both coordinates."""
        df = _readings("a", "2025-07-01 23:59:58", 2).iloc[::-1]
        df = df.assign(label_continuous=[0.2, 0.3], label_discrete=[0, 0],
                       latitude=df["latitude"] + 0.0000049, longitude=LON0 + 0.0000049)
        out = anonymise(df, decimals=5)
        self.assertEqual(out.columns.tolist(), ["date", "latitude", "longitude", "label_continuous", "label_discrete"])
        self.assertEqual(out["date"].tolist(), ["2025-07-01", "2025-07-01"])
        for axis in ("latitude", "longitude"):
            self.assertEqual(out[axis].tolist(), sorted(np.round(df[axis], 5)))

    def test_anonymise_puts_good_first_and_bad_last_so_bad_is_drawn_on_top(self):
        """Draw poor conditions last so overlapping markers in kepler.gl leave them visible."""
        df = _readings("a", "2025-07-01 10:00:00", 3).assign(label_continuous=[1.7, 0.2, 1.0], label_discrete=[2, 0, 1])
        self.assertEqual(anonymise(df, decimals=5)["label_discrete"].tolist(), [0, 1, 2])


class InferenceTest(unittest.TestCase):
    def test_inference_respects_feature_order_and_classifies_rounded_scores(self):
        """Use the saved feature order and make map classes agree with the displayed scores."""
        model = Mock(spec=XGBRegressor)
        model.get_booster.return_value.feature_names = ["score_mild", "speed"]
        model.predict.return_value = np.array([0.4994, 0.4996, 1.4994, 1.4996])
        labelled = add_labels(_readings("a", "2025-07-01", 4), model, decimals=3)
        features = model.predict.call_args.args[0]
        self.assertEqual(list(features), ["score_mild", "speed"])
        self.assertEqual(labelled["label_continuous"].tolist(), [0.499, 0.5, 1.499, 1.5])
        self.assertEqual(labelled["label_discrete"].tolist(), [0, 1, 1, 2])


def _write_trip(paths: config.SamplePaths) -> pd.DataFrame:
    """Record a 3 km trip, a slow reading at point 10 and an identical bike trip."""
    trip = _readings("hash", "2025-07-01", 31)
    trip.loc[10, "speed"] = 1.0
    raw = trip.rename(columns={"device": "deviceHash", "latitude": "lat", "longitude": "lon"})
    paths.raw_dir.mkdir()
    records = pd.concat([raw.assign(vehicleType="Car"), raw.assign(vehicleType="Bike")])
    records.to_csv(paths.raw_dir / "street.csv", index=False)
    return trip


def _write_map_inputs(paths: config.SamplePaths, trip: pd.DataFrame) -> None:
    """Use junctions at readings 1 and 29 and an exclusion area around reading 20."""
    # Re-read the CSV exactly as the OSM join does to preserve coordinate precision.
    locations = pd.read_csv(paths.raw_dir / "street.csv", usecols=["lat", "lon"])
    locations.drop_duplicates().assign(distance=1.0).to_parquet(paths.road_locations)
    points = list(zip(trip["latitude"], trip["longitude"]))
    side = (LAT0, LON0 + 0.001)
    ways = [
        _way(1, "primary", points),
        _way(2, "residential", [points[1], side]),
        _way(3, "residential", [points[29], side]),
    ]
    paths.payload_dir.mkdir()
    (paths.payload_dir / "batch.json").write_text(json.dumps({"points": [], "elements": ways}))
    lat = trip.loc[20, "latitude"]
    _write_areas(paths.excluded_areas, [_box(lat - STEP_LAT / 4, lat + STEP_LAT / 4)])


def _write_model(directory: Path) -> None:
    """Save a real XGBoost model with the metadata read by the exporter."""
    model = XGBRegressor(n_estimators=2, max_depth=1, n_jobs=1)
    features = pd.DataFrame({"vibration_magnitude": [0., 1., 2.], "speed": [10., 20., 30.]})
    model.fit(features, np.array([0., 1., 2.]))
    metadata = directory / "extra_files" / "reproducibility.json"
    metadata.parent.mkdir(parents=True)
    metadata.write_text(json.dumps({"best_trial_run_id": "run1"}))
    model.save_model(directory / "model.ubj")


class ExportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.paths = config.SamplePaths(
            raw_dir=root / "raw", road_locations=root / "roads.parquet",
            payload_dir=root / "payloads", excluded_areas=root / "excluded_areas.geojson",
            winner_model=root / "model", output_dir=root / "out",
        )
        trip = _write_trip(self.paths)
        _write_map_inputs(self.paths, trip)
        _write_model(self.paths.winner_model)

    def test_kepler_exports_contain_the_same_filtered_points_in_both_languages(self):
        """Verify that both CSVs and the summary describe the same filtered trip after inference."""
        settings = config.SampleConfig()
        sample, counts = build_visualisation_sample(settings, self.paths)
        *csv_paths, summary_path = write_sample(sample, counts, settings, self.paths)

        self.assertEqual(counts["car_readings"], 31)
        self.assertEqual(counts["cut_at_junctions"], 29)
        self.assertEqual(counts["moving"], 28)
        self.assertEqual(counts["outside_excluded_areas"], 27)
        expected = [round(LAT0 + i * STEP_LAT, settings.coordinate_decimals)
                    for i in range(1, 30) if i not in (10, 20)]
        self.assertCountEqual(sample["latitude"], expected)
        self.assert_exported_points(csv_paths, sample)

        summary = json.loads(summary_path.read_text())
        self.assertEqual(summary["rows_after_step"], counts)
        self.assertEqual(summary["winner_run_id"], "run1")

    def assert_exported_points(self, csv_paths: list[Path], sample: pd.DataFrame) -> None:
        files = {path.name: path for path in csv_paths}
        expected = {"road_quality_points_en.csv": "en", "road_quality_points_de.csv": "de"}
        self.assertEqual(files.keys(), expected.keys())
        for name, language in expected.items():
            with self.subTest(language=language):
                names = config.COLUMN_NAMES[language]
                self.assertEqual(set(names), set(sample.columns))
                pd.testing.assert_frame_equal(pd.read_csv(files[name]), sample.rename(columns=names))


class CliTest(unittest.TestCase):
    def test_cli_defaults_and_explicit_overrides(self):
        """Ensure map settings and output paths survive command-line parsing with the intended types."""
        argv = ["--centre-lat", "51.05", "--radius-km", "12", "--coordinate-decimals", "4", "--output-dir", "elsewhere"]
        settings, paths = parse_args(argv)
        self.assertEqual(settings, config.SampleConfig(centre_lat=51.05, radius_km=12.0, coordinate_decimals=4))
        self.assertEqual(paths, config.SamplePaths(output_dir=Path("elsewhere")))
        self.assertEqual(parse_args([]), (config.SampleConfig(), config.SamplePaths()))


if __name__ == "__main__":
    unittest.main()
