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

"""Offline checks for Overpass requests and resuming interrupted crawls."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import requests

from src.ds_building.open_street_map_data.api import api_coms
from src.ds_building.open_street_map_data.api.run_api_crawling import crawl_api_data


def response(status=200, **payload):
    """Create a local HTTP response using the same JSON decoder as a live request."""
    result = requests.Response()
    result.status_code = status
    result._content = json.dumps(payload).encode()
    return result


class OverpassTest(unittest.TestCase):
    def test_query_uses_latitude_first_and_keeps_surface_queries_optional(self):
        """Keep the search centred on the reading and request extra tags only when enabled."""
        with (
            redirect_stdout(None),
            patch.object(requests, "post", return_value=response(elements=[])) as post,
        ):
            for extended in (False, True):
                api_coms.request_api_labels_multi(
                    [(15, 51)], radius_m=10, include_surface_features=extended
                )
                query = post.call_args.kwargs["data"]["data"]
                self.assertIn('way(around:10,51,15)["highway"]', query)
                for tag in ("surface", "smoothness"):
                    self.assertEqual(f'way(around:10,51,15)["{tag}"]' in query, extended)
                self.assertIn("out tags geom;", query)

    def test_transient_failures_switch_servers_but_bad_queries_stop(self):
        """Recover from a timeout and rate limit without retrying an invalid request."""
        replies = [requests.Timeout(), response(429), response(elements=[]), response(400)]
        with (
            redirect_stdout(None),
            patch.object(api_coms, "OVERPASS_URLS", ["first", "second"]),
            patch("time.sleep"),
            patch.object(requests, "post", side_effect=replies) as post,
        ):
            api_coms._overpass_with_retries("query", max_tries_per_server=2)
            self.assertEqual([call.args[0] for call in post.call_args_list], ["first", "first", "second"])
            with self.assertRaises(requests.HTTPError):
                api_coms._overpass_with_retries("invalid")
            self.assertEqual(post.call_count, 4)

    def test_rerun_requests_only_incomplete_batches(self):
        """Record valid empty results but leave partial responses eligible for another run."""
        replies = [
            response(elements=[]),
            response(elements=[], remark="runtime error"),
            response(elements=[{"id": 7}]),
            response(elements=[]),
        ]
        with (
            tempfile.TemporaryDirectory() as folder,
            redirect_stdout(None),
            patch("time.sleep"),
            patch.object(requests, "post", side_effect=replies) as post,
        ):
            output = Path(folder) / "output"
            (Path(folder) / "input.csv").write_text("lat,lon\n51,17\n51,15\n51,16\n51,15\n")
            crawl_api_data(folder, str(output), batch_size=1, save_raw_json=True)
            (audit,) = (output / "requested_points").glob("*.csv")
            self.assertEqual(audit.read_text().splitlines(), ["lon,lat", "15.0,51.0", "17.0,51.0"])
            files = sorted((output / "payloads").glob("*.json"))
            self.assertEqual(len(files), 2)
            self.assertEqual(
                json.loads(files[1].read_text()), {"points": [[17, 51]], "elements": [{"id": 7}]}
            )

            crawl_api_data(folder, str(output), batch_size=1, save_raw_json=True)
            self.assertEqual(post.call_count, 4)
            self.assertIn("around:25,51.0,16.0", post.call_args.kwargs["data"]["data"])
