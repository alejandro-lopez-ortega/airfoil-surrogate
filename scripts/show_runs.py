"""
Every recorded run_cv.py call, as a table in the terminal.

    uv run scripts/show_runs.py              # all runs, oldest first
    uv run scripts/show_runs.py --full       # only runs over all five folds

M4 week 2. The same records the MLflow UI shows:

    uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

cd_mae is in original units. `dirty` is True when the run started with
uncommitted changes, so its commit does not describe the code that ran.
"""

from __future__ import annotations

import argparse

import mlflow
import pandas as pd

from run_cv import TRACKING_URI
from versions import DATA_VERSION


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="only runs over all five folds")
    args = ap.parse_args()

    mlflow.set_tracking_uri(TRACKING_URI)
    r = mlflow.search_runs(experiment_names=[f"cv_{DATA_VERSION}"], order_by=["start_time"])
    if r.empty:
        raise SystemExit(f"no runs recorded in experiment cv_{DATA_VERSION} yet")
    want = {"tags.mlflow.runName": "run", "params.folds": "folds", "metrics.cl_mae": "cl_mae",
            "metrics.cd_mae": "cd_mae", "metrics.cm_mae": "cm_mae", "metrics.seconds": "seconds",
            "tags.mlflow.source.git.commit": "commit", "tags.git_dirty": "dirty", "status": "status"}
    t = r.reindex(columns=list(want)).rename(columns=want)
    t["commit"] = t["commit"].str[:7]
    if args.full:
        t = t[t["folds"] == "all"]
    pd.set_option("display.width", 200)
    print(t.to_string(index=False, float_format=lambda x: f"{x:.4g}"))


if __name__ == "__main__":
    main()
