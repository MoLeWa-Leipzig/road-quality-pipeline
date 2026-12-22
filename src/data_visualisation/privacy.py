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

"""Privacy steps: cut trip ends back to junctions, cap the point density, reduce to the published columns."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.data_visualisation.config import OUTPUT_COLUMNS
from src.data_visualisation.geo import to_metres


def trip_ids(readings: pd.DataFrame, gap_s: float) -> pd.Series:
    """Trip number (1, 2, ...) per reading, indexed like ``readings``.

    A trip starts at a device's first reading and after every pause longer than ``gap_s`` seconds.
    """
    readings_by_device_and_time = readings.sort_values(["device", "timestamp"])
    time_since_previous_reading = readings_by_device_and_time.groupby("device")["timestamp"].diff()
    seconds_since_previous_reading = time_since_previous_reading.dt.total_seconds()

    first_reading_of_device = seconds_since_previous_reading.isna()
    starts_a_trip = first_reading_of_device | (seconds_since_previous_reading > gap_s)
    # Counting the trip starts seen so far gives every reading the number of the trip it belongs to.
    trip_number = starts_a_trip.cumsum()
    return trip_number.reindex(readings.index)


def _passes_junction(
    reading_x: np.ndarray, reading_y: np.ndarray, junctions: np.ndarray, snap_m: float
) -> np.ndarray:
    """Mark readings close to a junction using projected coordinates in metres."""
    junction_x, junction_y = to_metres(junctions[:, 0], junctions[:, 1])
    junction_tree = cKDTree(np.column_stack([junction_x, junction_y]))
    # The tree returns infinity when it finds no junction within the search radius.
    distance, _ = junction_tree.query(np.column_stack([reading_x, reading_y]), distance_upper_bound=snap_m)
    return distance <= snap_m


def _metres_from_trip_start(trip: pd.Series, reading_x: np.ndarray, reading_y: np.ndarray) -> pd.Series:
    """Accumulate distance along each trip in chronological order."""
    dx = np.diff(reading_x, prepend=reading_x[:1])
    dy = np.diff(reading_y, prepend=reading_y[:1])
    step_m = pd.Series(np.hypot(dx, dy), index=trip.index)
    # The gap from the previous trip's last reading is not part of this trip.
    first_in_trip = trip.ne(trip.shift())
    step_m.loc[first_in_trip] = 0.0
    return step_m.groupby(trip).cumsum()


def _junction_bounds(
    trip: pd.Series, metres_from_start: pd.Series, passes_junction: np.ndarray, min_m: float
) -> tuple[pd.Series, pd.Series]:
    """Return each trip's first and last eligible junction in metres from the start."""
    trip_length = metres_from_start.groupby(trip).transform("max")
    metres_to_end = trip_length - metres_from_start

    # Check the minimum distance separately at each end of the trip.
    can_start = passes_junction & (metres_from_start >= min_m)
    can_end = passes_junction & (metres_to_end >= min_m)

    first_m = metres_from_start.where(can_start).groupby(trip).transform("min")
    last_m = metres_from_start.where(can_end).groupby(trip).transform("max")
    return first_m, last_m


def cut_at_junctions(
    readings: pd.DataFrame, junctions: np.ndarray, min_m: float, snap_m: float, gap_s: float
) -> pd.DataFrame:
    """Trim trip ends at junctions without removing other trips on the same streets.

    A reading within ``snap_m`` of a junction counts as a crossing. Skip at least ``min_m`` from
    each end before looking for a crossing, so even a trip from a corner house loses its first metres.
    """
    in_trip_order = readings.assign(trip=trip_ids(readings, gap_s)).sort_values(["trip", "timestamp"])
    trip = in_trip_order["trip"]
    reading_x, reading_y = to_metres(in_trip_order["latitude"], in_trip_order["longitude"])

    passes_junction = _passes_junction(reading_x, reading_y, junctions, snap_m)
    metres_from_start = _metres_from_trip_start(trip, reading_x, reading_y)
    first_m, last_m = _junction_bounds(trip, metres_from_start, passes_junction, min_m)

    # Keep both junctions. A missing boundary (NaN) excludes the whole trip.
    between_junctions = metres_from_start.between(first_m, last_m)
    kept_indices = in_trip_order.index[between_junctions]
    return readings.loc[kept_indices]


def thin_to_single_pass(readings: pd.DataFrame, cell_m: float, rng: np.random.Generator) -> pd.DataFrame:
    """Keep one random reading per ``cell_m`` grid cell to limit point density.

    Otherwise, stops, slow manoeuvring and often-driven streets stand out as denser lines.
    """
    reading_x, reading_y = to_metres(readings["latitude"], readings["longitude"])
    grid_cell = pd.DataFrame({"column": np.floor(reading_x / cell_m), "row": np.floor(reading_y / cell_m)},
                             index=readings.index)
    # After shuffling, the first reading of each cell is a random one.
    shuffled_grid_cell = grid_cell.sample(frac=1, random_state=rng)
    one_reading_per_cell = shuffled_grid_cell.groupby(["column", "row"]).head(1).index
    return readings.loc[one_reading_per_cell]


def anonymise(readings: pd.DataFrame, decimals: int) -> pd.DataFrame:
    """Keep only date, rounded position and the two labels; sort so the row order no longer follows the drives.

    Device and time of day are dropped, the date stays to show when the road was in that state. Rows are
    sorted by class from good to bad, then by date and position. Map tools such as kepler.gl draw points
    in row order, so overlapping bad points stay on top when zoomed out. Sorting instead of shuffling
    keeps the output reproducible without a seed to invert.
    """
    published = pd.DataFrame({
        "date": readings["timestamp"].dt.strftime("%Y-%m-%d"),
        "latitude": readings["latitude"].round(decimals),
        "longitude": readings["longitude"].round(decimals),
        "label_continuous": readings["label_continuous"],
        "label_discrete": readings["label_discrete"],
    })
    sort_order = ["label_discrete", "date", "latitude", "longitude"]
    # Dropping the old index removes the last trace of the order in which the readings were taken.
    sorted_rows = published.sort_values(sort_order).reset_index(drop=True)
    return sorted_rows[OUTPUT_COLUMNS]
