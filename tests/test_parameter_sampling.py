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

"""Reproducible hyperparameter selection and model configuration."""

import unittest
from unittest.mock import patch

from src.experiments.hp_optimisation import ann, ridge, xgboost
from src.experiments.hp_optimisation.parameter_sampling import sample_parameter_combinations


class ParameterSamplingTest(unittest.TestCase):
    def test_seed_reproduces_unique_combinations_in_the_same_order(self):
        """Keep parameter IDs reproducible when comparing training scenarios."""
        grid = {"max_depth": [3, 5, 8], "learning_rate": [0.05, 0.1]}
        sample = sample_parameter_combinations(grid, 4, random_state=7)
        repeated = sample_parameter_combinations(grid, 4, random_state=7)

        self.assertEqual(sample, repeated)
        self.assertEqual(len(sample), 4)
        pairs = {(params["max_depth"], params["learning_rate"]) for params in sample}
        self.assertEqual(len(pairs), 4)

    def test_sampling_rejects_more_combinations_than_available(self):
        """Reject an oversized search before any model training starts."""
        with self.assertRaises(ValueError):
            sample_parameter_combinations({"max_depth": [3, 5]}, 3)

    def test_reported_parameters_match_each_model_configuration(self):
        """Check that the settings reported for each trial reach the model unchanged."""
        for module, optimise in [
            (ridge, ridge.run_ridge_optimisation),
            (xgboost, xgboost.run_xgb_optimisation),
            (ann, ann.run_ann_optimisation),
        ]:
            with patch.object(module, "run_model_optimisation") as run:
                optimise("A", None, n_parameter_sets=3, log_to_mlflow=False)

            with self.subTest(model=module.__name__):
                trials = run.call_args.kwargs["parameter_runs"]
                self.assertEqual([trial.parameter_set_id for trial in trials], [0, 1, 2])
                for trial in trials:
                    self.assertTrue(trial.parameters)
                    for name, value in trial.parameters.items():
                        self.assertEqual(getattr(trial.model_config, name), value)
