"""The M4 gate: a checkout with `dvc pull` done reproduces the M3 numbers.

    uv run pytest -m data          # about 6 minutes on the development machine

Every test here runs one of the repo's own scripts as a subprocess from the
repo root, the way the README documents it, and compares its output with the
files committed at M3. They need data/, models/ and a GPU for the exact
checks; without data/ they skip and say why. CI does not run them until the
runner can pull from a remote (M6).

Tolerances, from NOTES.md:
  linear      max |new - old| ~1e-12: least squares, deterministic
  mlp_tuned   0 on the development machine: the torch GPU path is bit-reproducible
              (23 Sep); on a CPU the same bundle reloads to ~3e-6 (M4 week 2)
  gbm         tree counts identical, MAE within ~1e-5: LightGBM is not bit-for-bit
              from run to run (21 Sep)
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from train_gbm import TARGETS
from versions import DATA_VERSION, DATASET, versioned

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models" / f"mlp_tuned_{DATA_VERSION}"
KEY = ["airfoil", "re", "alpha"]
PRED = [f"{t}_pred" for t in TARGETS]
N_ROWS = {"v2": 295_326}[DATA_VERSION]


def _need(*paths: Path) -> None:
    missing = [str(p) for p in paths if not (p if p.is_absolute() else ROOT / p).exists()]
    if missing:
        pytest.skip(f"not in this checkout (dvc pull?): {missing}")


def _run(*args: str, timeout: int = 1200) -> subprocess.CompletedProcess:
    """Run a script with this environment's interpreter, from the repo root."""
    cmd = [sys.executable, *args]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0, (
        f"{' '.join(args)} exited {r.returncode}\n--- stdout ---\n{r.stdout[-3000:]}"
        f"\n--- stderr ---\n{r.stderr[-3000:]}"
    )
    return r


def _max_abs_diff(new: Path, old: Path, folds=None) -> dict[str, float]:
    """Row-for-row comparison of two OOF files on the three *_pred columns."""
    a = pd.read_parquet(new, columns=KEY + ["fold"] + PRED)
    b = pd.read_parquet(old, columns=KEY + ["fold"] + PRED)
    if folds is not None:
        b = b[b["fold"].isin(folds)]
    assert len(a) == len(b), f"{len(a):,} new rows vs {len(b):,} committed"
    m = a.merge(b, on=KEY, suffixes=("_new", "_old"), validate="one_to_one")
    assert len(m) == len(a), "row keys differ between the new and the committed file"
    return {t: float(np.abs(m[f"{t}_pred_new"] - m[f"{t}_pred_old"]).max()) for t in TARGETS}


@pytest.fixture(scope="module")
def cuda() -> bool:
    torch = pytest.importorskip("torch")
    return torch.cuda.is_available()


# --- the dataset and its anchors ------------------------------------------------------

def test_dataset_rebuild_check():
    _need(ROOT / DATASET)
    r = _run("scripts/build_dataset.py", "--check")
    assert f"{N_ROWS:,} rows" in r.stdout, r.stdout[-800:]

def test_dataset_rebuilds_identically(tmp_path):
    """The pulled dataset is exactly what build_dataset.py makes from the pulled
    polars, QC, geometry and fold files. Checked by hand 14 Oct; now a gate."""
    _need(ROOT / DATASET, ROOT / "data/processed/m2_polars_v1.csv")
    out = tmp_path / "dataset.parquet"
    _run("scripts/build_dataset.py", "--out", str(out))
    pd.testing.assert_frame_equal(pd.read_parquet(out), pd.read_parquet(ROOT / DATASET))


def test_fold_file_covers_the_polars():
    _need(ROOT / "data/processed/m2_polars_v1.csv")
    r = _run("scripts/make_folds.py", "--check")
    assert "1628 airfoils" in r.stdout


def test_cst_gates():
    _need(ROOT / "data/raw")
    r = _run("scripts/fit_cst.py", "--gates")
    assert "NeuralFoil CL =" in r.stdout, "fit_cst.py --gates printed no NeuralFoil CL"
    cl = float(r.stdout.split("NeuralFoil CL =")[1].split()[0])
    assert abs(cl - 0.5580) < 0.02, f"NACA 0012, alpha 5, Re 1e6: NeuralFoil CL {cl:.4f} vs XFOIL 0.5580"


# --- the models, from the config, against the committed predictions --------------------

def test_linear_reproduces_committed_predictions(tmp_path):
    _need(ROOT / DATASET, versioned("m3_oof_linear", "parquet"))
    out = tmp_path / "linear.parquet"
    _run("scripts/run_cv.py", "--model", "linear", "--out", str(out))
    d = _max_abs_diff(out, versioned("m3_oof_linear", "parquet"))
    assert max(d.values()) < 1e-9, d


def test_mlp_tuned_reproduces_committed_predictions(tmp_path, cuda):
    _need(ROOT / DATASET, versioned("m3_oof_mlp_tuned", "parquet"))
    out = tmp_path / "mlp_tuned.parquet"
    _run("scripts/run_cv.py", "--model", "mlp_tuned", "--out", str(out), timeout=3600)
    d = _max_abs_diff(out, versioned("m3_oof_mlp_tuned", "parquet"))
    tol = 0.0 if cuda else 1e-5      # the GPU path is bit-reproducible; a CPU is not the same path
    assert max(d.values()) <= tol, f"max |new - committed| per target: {d} (tolerance {tol})"


def test_gbm_tree_counts_and_mae(tmp_path):
    _need(ROOT / DATASET, versioned("m3_oof", "parquet"), versioned("m3_gain", "csv"))
    out = tmp_path / "gbm.parquet"
    _run("scripts/run_cv.py", "--model", "gbm", "--out", str(out))
    new = pd.read_parquet(out, columns=KEY + TARGETS + PRED)
    old = pd.read_parquet(versioned("m3_oof", "parquet"), columns=KEY + TARGETS + PRED)
    m = new.merge(old, on=KEY, suffixes=("_new", "_old"), validate="one_to_one")
    for t in TARGETS:
        mae_new = np.abs(m[f"{t}_pred_new"] - m[f"{t}_new"]).mean()
        mae_old = np.abs(m[f"{t}_pred_old"] - m[f"{t}_old"]).mean()
        assert abs(mae_new - mae_old) < 1e-5, f"{t}: MAE {mae_new:.7f} vs committed {mae_old:.7f}"
    # Tree counts: the same check Friday's gate used, through compare_oof.py.
    r = _run("scripts/compare_oof.py", str(out), str(versioned("m3_oof", "parquet")),
             "--trees", str(out.with_suffix(".diag.csv")), str(versioned("m3_gain", "csv")))
    assert "identical" in r.stdout, r.stdout[-800:]


def test_saved_bundles_reload_to_committed_predictions(cuda):
    _need(MODELS / "fold0.pt", versioned("m3_oof_mlp_tuned", "parquet"))
    r = _run("scripts/check_bundles.py", str(MODELS), str(versioned("m3_oof_mlp_tuned", "parquet")))
    worst = re.search(r"worst\s+([0-9.e+-]+)", r.stdout)
    assert worst, r.stdout[-800:]
    tol = 0.0 if cuda else 1e-5
    assert float(worst.group(1)) <= tol, f"worst reload difference {worst.group(1)} (tolerance {tol})"
    assert len(list(MODELS.glob("fold*.pt"))) == 5
