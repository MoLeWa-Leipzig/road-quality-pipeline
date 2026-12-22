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

"""Configuration constants for OpenStreetMap crawling and label mapping."""

OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]
OVERPASS_USER_AGENT = (
    "build-road-quality-dataset/0.1.0 "
    "(OpenStreetMap road-quality dataset builder; set OSM_OVERPASS_USER_AGENT for contact info)"
)

# Maximum offset from a mapped road centreline for a car measurement.
MAX_POINT_DISTANCE_M = 6

# Ways within 10 cm of the shortest distance vote on the location tags.
CLOSEST_WAYS_MARGIN_M = 0.10

# Only these highway values participate in matching.
HIGHWAY_ALLOWED_CAR_STREETS = [
    # Roads
    "motorway",
    "trunk",
    "primary",
    "secondary",
    "tertiary",
    "unclassified",
    "residential",

    # Link roads
    "motorway_link",
    "trunk_link",
    "primary_link",
    "secondary_link",
    "tertiary_link",

    # Special road types that are still generally car-drivable streets/roads
    "living_street",
    "service",
    "track",
    "passing_place",
]
