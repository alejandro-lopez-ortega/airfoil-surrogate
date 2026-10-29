"""M5's claim as tests: the serving path, from each .dat file, reproduces M3.

Marker `data`: needs data/, models/ and results/ after `dvc pull`, and skips,
naming what's missing, when they aren't there. Run from the repo root, like
every other data gate: `uv run pytest -m data`.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from airfoil_surrogate.features import ALPHA_RANGE, RE_RANGE

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models" / "mlp_tuned_v2"
OOF = ROOT / "results" / "m3_oof_mlp_tuned_v2.parquet"
DATASET = ROOT / "data" / "processed" / "m3_dataset_v2.parquet"
RAW = ROOT / "data" / "raw" / "uiuc"
TOL = 1e-5        # serving path vs committed OOF, either device (27 Oct: worst 4.3e-6 GPU, 4.8e-6 CPU)


def need(*paths: Path) -> None:
    missing = [str(p.relative_to(ROOT)) for p in paths if not p.exists()]
    if missing:
        pytest.skip(f"missing {missing}: run `dvc pull`")


def test_dataset_grid_matches_the_served_ranges():
    need(DATASET)
    df = pd.read_parquet(DATASET, columns=["alpha", "re"])
    assert (df["alpha"].min(), df["alpha"].max()) == ALPHA_RANGE
    assert (df["re"].min(), df["re"].max()) == RE_RANGE


def test_check_serving_reproduces_every_airfoil():
    need(MODELS / "fold0.pt", OOF, DATASET, RAW)
    run = subprocess.run(
        [sys.executable, "scripts/check_serving.py", str(MODELS.relative_to(ROOT)),
         str(OOF.relative_to(ROOT)), "--tol", str(TOL)],
        cwd=ROOT, capture_output=True, text=True,
    )
    out = run.stdout + run.stderr
    assert run.returncode == 0, out[-3000:]
    assert "1609 airfoils" in out, out[-3000:]
    assert "inputs:  0 (airfoil, re) groups differ" in out, out[-3000:]
    worst = float(re.search(r"^worst ([0-9.e+-]+)", out, re.M).group(1))
    assert 0 <= worst <= TOL, out[-3000:]
