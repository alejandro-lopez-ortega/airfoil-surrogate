"""scripts/compare_oof.py: the comparison every gate since M3 has used, as a
script, checked on two synthetic OOF files whose differences are planted.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from train_gbm import TARGETS

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "compare_oof.py"
KEY = ["airfoil", "re", "alpha"]


def _oof(dataset: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    oof = dataset[KEY + ["fold"] + TARGETS].copy()
    for t in TARGETS:
        oof[f"{t}_pred"] = oof[t] + rng.normal(0, 0.01, len(oof))
        oof[f"{t}_floor"] = oof[t].mean()
    return oof


@pytest.fixture
def pair(dataset, tmp_path):
    """new == old, written to two files; tests perturb `new` before writing."""
    old = _oof(dataset)
    return old, tmp_path / "new.parquet", tmp_path / "old.parquet"


def _run(*args, tol=None) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(SCRIPT), *map(str, args)]
    if tol is not None:
        cmd += ["--tol", str(tol)]
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)


def _max_lines(stdout: str) -> dict[str, float]:
    out = {}
    for line in stdout.splitlines():
        for t in TARGETS:
            if line.strip().startswith(t + " ") and "max |new - old|" in line:
                out[t] = float(line.split("max |new - old|")[1].split()[0])
    return out


def test_identical_files_give_zeros_and_exit_0(pair):
    old, new_p, old_p = pair
    old.to_parquet(new_p, index=False)
    old.to_parquet(old_p, index=False)
    r = _run(new_p, old_p, tol=0)
    assert r.returncode == 0, r.stderr
    assert f"{len(old):,} rows, folds [0, 1, 2, 3, 4]" in r.stdout
    assert _max_lines(r.stdout) == {t: 0.0 for t in TARGETS}


def test_a_planted_difference_is_reported_and_tol_decides_the_exit(pair):
    old, new_p, old_p = pair
    new = old.copy()
    new.loc[new.index[7], "cl_pred"] += 1e-3
    new.to_parquet(new_p, index=False)
    old.to_parquet(old_p, index=False)

    r = _run(new_p, old_p)                       # no --tol: report, exit 0
    assert r.returncode == 0
    d = _max_lines(r.stdout)
    assert d["cl"] == pytest.approx(1e-3, rel=1e-3) and d["cm"] == 0.0 and d["log10_cd"] == 0.0

    r = _run(new_p, old_p, tol=1e-2)             # within tolerance
    assert r.returncode == 0

    r = _run(new_p, old_p, tol=0)                # breach
    assert r.returncode == 1
    assert "FAILED" in r.stderr and "1.000e-03" in r.stderr


def test_a_partial_run_is_compared_on_its_own_folds(pair):
    old, new_p, old_p = pair
    old[old["fold"] == 2].to_parquet(new_p, index=False)
    old.to_parquet(old_p, index=False)
    r = _run(new_p, old_p, tol=0)
    assert r.returncode == 0, r.stderr
    assert f"{(old['fold'] == 2).sum():,} rows, folds [2]" in r.stdout


def test_rows_must_match_one_to_one(pair):
    old, new_p, old_p = pair
    old.iloc[1:].to_parquet(new_p, index=False)  # one row missing, same folds
    old.to_parquet(old_p, index=False)
    r = _run(new_p, old_p)
    assert r.returncode != 0
    assert "row sets differ" in r.stderr


def _diag(trees: dict[tuple[int, str], int]) -> pd.DataFrame:
    rows = []
    for (fold, target), n in trees.items():
        for feat in ("u0", "l0", "alpha"):          # several rows per fit, like the real file
            rows.append({"fold": fold, "feature": feat, "gain": 1.0, "target": target, "trees": n})
    return pd.DataFrame(rows)


def test_tree_counts_identical_or_different(pair, tmp_path):
    old, new_p, old_p = pair
    old.to_parquet(new_p, index=False)
    old.to_parquet(old_p, index=False)
    counts = {(f, t): 1000 + 10 * f + i for f in range(5) for i, t in enumerate(TARGETS)}
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    _diag(counts).to_csv(a, index=False)
    _diag(counts).to_csv(b, index=False)
    r = _run(new_p, old_p, "--trees", a, b)
    assert r.returncode == 0, r.stderr
    assert "tree counts: identical (15 fits)" in r.stdout

    changed = {**counts, (3, "cm"): 9999}
    _diag(changed).to_csv(b, index=False)
    r = _run(new_p, old_p, "--trees", a, b)
    assert r.returncode == 0                       # --trees reports; --tol decides exits
    assert "tree counts: DIFFERENT" in r.stdout and "9999" in r.stdout
