"""The fold assignment (scripts/make_folds.py) and the committed fold file.

configs/m3_folds_v1.csv is the anchor every M3 number is keyed to. It is
tracked in git, so these tests run anywhere, including CI; the extra check
against the polars file only fires when data/ is present.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import make_folds as mf


def test_assign_folds_balanced_in_range_and_deterministic():
    names = [f"a{i}" for i in range(1628)]
    f = mf.assign_folds(names)
    assert set(f) == set(range(5))
    counts = np.bincount(f)
    assert counts.max() - counts.min() <= 1
    assert sorted(counts.tolist()) == [325, 325, 326, 326, 326]
    assert np.array_equal(f, mf.assign_folds(names))              # same seed, same file
    assert not np.array_equal(f, mf.assign_folds(names, seed=7))  # the seed is live


def test_assign_folds_is_shuffled_not_round_robin():
    names = [f"a{i}" for i in range(100)]
    f = mf.assign_folds(names)
    assert not np.array_equal(f, np.arange(100) % 5)


def test_read_manifest_drops_comments_and_adds_dat_once(tmp_path):
    p = tmp_path / "m.txt"
    p.write_text("# header line\n# another\nclarky\nn0012.dat\n\n  e423  \n")
    assert mf.read_manifest(p) == ["clarky.dat", "n0012.dat", "e423.dat"]


def _good(n=20):
    return pd.DataFrame({"airfoil": [f"a{i}.dat" for i in range(n)],
                         "fold": mf.assign_folds([str(i) for i in range(n)])})


@pytest.fixture
def no_polars(monkeypatch, tmp_path):
    """verify() also checks the fold file against data/processed/m2_polars_v1.csv
    when that file exists. The synthetic frames below must not be compared with
    the real polars, so point it at a file that is not there."""
    monkeypatch.setattr(mf, "POLARS", tmp_path / "no_polars_here.csv")


def test_verify_accepts_a_good_frame(no_polars, capsys):
    mf.verify(_good())
    assert "folds" in capsys.readouterr().out


def test_verify_rejects_duplicates_missing_folds_and_imbalance(no_polars):
    d = _good()
    with pytest.raises(AssertionError, match="duplicate"):
        mf.verify(pd.concat([d, d.iloc[:1]], ignore_index=True))
    with pytest.raises(AssertionError, match="folds present"):
        mf.verify(d[d["fold"] != 3])
    with pytest.raises(AssertionError, match="unbalanced"):
        mf.verify(d.assign(fold=[0] * 10 + [1, 2, 3, 4] * 2 + [1, 2]))


def test_committed_fold_file_verifies(repo_root):
    path = repo_root / "configs" / "m3_folds_v1.csv"
    if not path.is_file():
        pytest.skip("configs/m3_folds_v1.csv not in this checkout")
    df = pd.read_csv(path)
    mf.verify(df)
    assert len(df) == 1628, "the v1 fold file covers the v1 manifest; v2 is a subset of it"
    assert df["airfoil"].is_monotonic_increasing, "make_folds writes the file sorted by airfoil"
    assert df["airfoil"].str.endswith(".dat").all()
