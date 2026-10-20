"""Shared fixtures for the airfoil-surrogate test suite.

The pipeline lives in scripts/ as flat modules that import each other
(`from train_gbm import TARGETS`), so the tests import them the same way.
pyproject.toml puts scripts/ and src/ on the path; the lines below do the
same thing for anyone running pytest from somewhere else.

Two kinds of test, separated by a marker (see pyproject.toml):

    (no marker)   runs anywhere: synthetic frames, configs/, no data/ or models/
    data          needs the DVC-tracked data and models, i.e. a local checkout
                  after `dvc pull`. `uv run pytest -m data` is the M4 gate:
                  a clean clone reproduces the M3 numbers. CI does not run it
                  until the runner can pull from a remote (M6).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for sub in ("scripts", "src"):
    p = str(ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from train_gbm import FEATURES, TARGETS  # noqa: E402

RE_GRID = [1e5, 3e5, 1e6, 3e6, 1e7]
ALPHA_GRID = np.arange(-5.0, 15.5, 1.0)        # 21 angles; the real grid has 41


def make_dataset(n_airfoils: int = 40, n_folds: int = 5, seed: int = 0,
                 alphas: np.ndarray = ALPHA_GRID) -> pd.DataFrame:
    """A small frame in the M3 dataset's schema with smooth, learnable targets.

    Every airfoil gets every (re, alpha) cell, so compute_floor never finds an
    empty one. Targets are a known function of the inputs plus a little noise:
    cl is thin-airfoil-like (linear in alpha, camber from the CST weights),
    log10_cd a drag bucket, cm set by the aft weights. Nothing here is physics;
    it is a frame the pipeline can be exercised on without data/.
    """
    rng = np.random.default_rng(seed)
    names = [f"syn{i:03d}.dat" for i in range(n_airfoils)]
    cst = rng.normal(0.15, 0.08, size=(n_airfoils, 18))
    cst[:, 17] = np.abs(cst[:, 17]) * 0.02           # te_thickness small, positive
    rows = []
    for i, name in enumerate(names):
        camber = cst[i, :8].mean() - cst[i, 8:16].mean()
        for re in RE_GRID:
            for alpha in alphas:
                cl = 0.11 * alpha + 1.5 * camber + 0.002 * alpha ** 2 + rng.normal(0, 0.03)
                cd = 0.006 + 0.0004 * (alpha - 2) ** 2 / (np.log10(re) - 4) + rng.normal(0, 5e-4)
                cm = -0.6 * (cst[i, 6] + cst[i, 7] - cst[i, 14] - cst[i, 15]) + rng.normal(0, 0.005)
                rows.append({
                    "airfoil": name, "re": re, "alpha": float(alpha), "fold": i % n_folds,
                    "cl_zigzag": 0.02, "cd_zigzag": 0.02,
                    "post_stall": alpha > 12.0, "sweep_reaches_stall": True,
                    "converged_via": "march", "fit_max_dy": 5e-4, "norm_rotation_deg": 0.0,
                    **dict(zip(FEATURES[:18], cst[i])),
                    "log10_re": np.log10(re),
                    "cl": cl, "log10_cd": np.log10(max(cd, 1e-4)), "cm": cm,
                })
    df = pd.DataFrame(rows)
    assert list(df[FEATURES].columns) == FEATURES and list(df[TARGETS].columns) == TARGETS
    return df


@pytest.fixture(scope="session")
def dataset() -> pd.DataFrame:
    return make_dataset()


@pytest.fixture
def repo_root() -> Path:
    return ROOT
