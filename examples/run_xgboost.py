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

"""Evaluate XGBoost on the synthetic drive in examples/."""

import logging

from src.experiments.hp_optimisation.pipeline import setup_data_config
from src.model_building.config.experiment_config import ExperimentConfig
from src.model_building.config.model_config import XGBoostModelConfig
from src.model_building.model_evaluation_pipeline import run_experiment


def main() -> None:
    """Report macro F1 across repeated splits for each matching method."""
    config = ExperimentConfig(
        experiment_name="manual_xgboost",
        case_type="A",
        all_osm_data=None,
        cross_validation_k=10,
        ds_version="v2.0",
        feature_set_name="all_features",
        features=[
            "vibration_x", "vibration_y", "vibration_z", "speed",
            "vibration_magnitude", "score_mild", "score_standard", "score_strict",
        ],
        model="XGBoost",
        test_set_percentage=0.3,
        xgb_model_config=XGBoostModelConfig(
            device="cpu", n_estimators=200, max_depth=8, min_child_weight=5,
            learning_rate=0.1, subsample=1.0, colsample_bytree=1.0, reg_lambda=0.5,
        ),
    )

    data = setup_data_config(
        manual_ds_dir="data/example/datasets",
        osm_ds_dir="data/example/osm",  # No OSM files are needed for case A.
        feature_ds_dir="data/example/features",
    )

    results = run_experiment(data, config, logger=logging.getLogger(__name__))
    if not results:
        raise SystemExit("No labelled datasets found. Follow the build step in examples/README.md first.")

    print(f"\nXGBoost macro F1 across {config.cross_validation_k} splits")
    print(f"{'Matching method':<18}{'Mean':>8}{'Std dev':>10}")
    for case_id, summary in sorted(results.items()):
        method = case_id.split("mappingprocedure")[1].split("_")[0]
        mean, std = summary.get_final_performance()
        print(f"{method:<18}{mean.f1_macro:>8.3f}{std.f1_macro:>10.3f}")


if __name__ == "__main__":
    main()
