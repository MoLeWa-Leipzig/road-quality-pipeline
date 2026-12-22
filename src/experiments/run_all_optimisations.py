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

import os
from pathlib import Path
import tempfile

from src.experiments.experiment_config_defaults import (
    ANN_N_PARAMETER_SETS,
    FEATURE_DS_DIR,
    LOG_TO_MLFLOW,
    RIDGE_N_PARAMETER_SETS,
    RUN_ON_RAY,
    SKIP_FEATURE_BUILD_IF_EXISTS,
    XGB_N_PARAMETER_SETS,
)
from src.experiments.hp_optimisation.ann import run_ann_optimisation
from src.experiments.hp_optimisation.pipeline import get_mlflow_tracking_uri
from src.experiments.hp_optimisation.ridge import run_ridge_optimisation
from src.experiments.hp_optimisation.xgboost import run_xgb_optimisation


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def run_all_optimisations() -> None:
    """Run all configured optimisation experiments serially."""
    # The all-OSM-points cases (B/C with use_all_osm=True) are left out for now:
    # with roughly 16x the training rows the ANN would run for weeks.
    for test_case, use_all_osm in [
        ("A", None),
        ("B", False),
        ("C", False),
    ]:
        run_ridge_optimisation(
            test_case,
            use_all_osm,
            n_parameter_sets=RIDGE_N_PARAMETER_SETS,
            log_to_mlflow=LOG_TO_MLFLOW,
        )
        run_xgb_optimisation(
            test_case,
            use_all_osm,
            n_parameter_sets=XGB_N_PARAMETER_SETS,
            log_to_mlflow=LOG_TO_MLFLOW,
        )
        run_ann_optimisation(
            test_case,
            use_all_osm,
            n_parameter_sets=ANN_N_PARAMETER_SETS,
            log_to_mlflow=LOG_TO_MLFLOW,
        )


def _read_feature_files(feature_dir: Path) -> dict[str, bytes]:
    """Check both sources before reading the tables for the Ray worker."""
    paths = []
    for source in ("manual", "osm"):
        directory = feature_dir / source
        tables = [path for path in directory.glob("*.parquet") if path.is_file()]
        if not tables:
            raise FileNotFoundError(f"No Parquet files in {directory}. Build the {source} feature cache locally.")
        paths.extend(tables)

    # Keep the source folder so manual and OSM files with the same name stay separate.
    return {path.relative_to(feature_dir).as_posix(): path.read_bytes() for path in paths}


def _run_with_feature_files(feature_files: dict[str, bytes]) -> None:
    """Rebuild the feature cache in a temporary directory on the Ray worker."""
    with tempfile.TemporaryDirectory(prefix="road-quality-data-") as temporary_dir:
        feature_dir = Path(temporary_dir) / FEATURE_DS_DIR
        for relative_path, contents in feature_files.items():
            output_path = feature_dir / relative_path
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(contents)

        # The data loader resolves its input paths relative to the working directory.
        previous_working_dir = Path.cwd()
        os.chdir(temporary_dir)
        try:
            run_all_optimisations()
        finally:
            os.chdir(previous_working_dir)


def _ray_runtime_env() -> dict:
    """Send project code and optional tracking settings to the worker."""
    env_vars = {}
    if LOG_TO_MLFLOW:
        env_vars["MLFLOW_TRACKING_URI"] = get_mlflow_tracking_uri()

    return {
        "working_dir": str(PROJECT_ROOT),
        "py_executable": "uv run --locked python",
        "excludes": [
            "/.venv", "/data", "/docs", "/.uv-cache-*", "/.git",
            "/.idea", "/.vscode", "/.history", "/.todo",
            "__pycache__", "*.pyc", ".DS_Store", ".env", ".env.*",
            "*_secret.py",
        ],
        "env_vars": env_vars,
    }


def run_all_optimisations_on_ray() -> None:
    """Send the feature tables once and run all searches on one GPU worker."""
    ray_address = os.environ.get("RAY_ADDRESS", "").strip()
    if not ray_address:
        raise RuntimeError("Set RAY_ADDRESS or set RUN_ON_RAY to False for local execution.")

    # The worker receives cached features only and cannot rebuild them from labelled inputs.
    if not SKIP_FEATURE_BUILD_IF_EXISTS:
        raise RuntimeError("Rebuild features locally, then set SKIP_FEATURE_BUILD_IF_EXISTS to True for Ray.")
    runtime_env = _ray_runtime_env()
    feature_files = _read_feature_files(PROJECT_ROOT / FEATURE_DS_DIR)

    # uv may need to download large CUDA wheels on the first run.
    os.environ.setdefault("RAY_CLIENT_MAX_CONNECTION_TIMEOUT_S", "600")
    os.environ.setdefault("RAY_CLIENT_SERVER_CHECK_CHANNEL_TIMEOUT_S", "600")

    import ray
    ray.init(address=ray_address, runtime_env=runtime_env)
    try:
        run_remote = ray.remote(num_gpus=1)(_run_with_feature_files)
        files_ref = ray.put(feature_files)
        ray.get(run_remote.remote(files_ref))
    finally:
        ray.shutdown()


if __name__ == "__main__":
    if RUN_ON_RAY:
        run_all_optimisations_on_ray()
    else:
        run_all_optimisations()
