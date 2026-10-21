"""The saved model (train_mlp.save_bundle / load_bundle / predict_bundle).

M4 week 2's bundle is what M5 will serve: weights, the standardiser's four
vectors, the feature list and each target's training range, in one torch file.
These tests train a tiny network on the synthetic frame, save it, and check
that a fresh process gets the same predictions back from the file alone, that
the three traps the bundle was built around are closed, and that
check_bundles.py's own comparison agrees with the in-process one.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

import train_mlp as tm  # noqa: E402
from train_gbm import FEATURES, TARGETS, split_train_val  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TINY = dict(hidden=[16, 16], lr=3e-3, weight_decay=0.0, batch_size=256,
            max_epochs=40, patience=5)


@pytest.fixture(scope="module")
def trained(dataset, tmp_path_factory):
    """One tiny network, trained once for this file, saved as fold0.pt."""
    d = tmp_path_factory.mktemp("bundle")
    test = dataset[dataset["fold"] == 0]
    train, val = split_train_val(dataset[dataset["fold"] != 0])
    preds, _ = tm.fit_predict_mlp(train, val, test, seed=0, params=TINY, save_to=d / "fold0")
    return dict(path=d / "fold0.pt", preds=preds, train=train, test=test, dir=d)


# --- what is in the file -------------------------------------------------------------

def test_bundle_holds_everything_a_fresh_process_needs(trained):
    assert trained["path"].is_file()
    b = torch.load(trained["path"], map_location="cpu", weights_only=True)   # trap 2: no numpy
    assert set(b) >= {"state_dict", "hidden", "features", "targets", "x_mean", "x_std",
                      "y_mean", "y_std", "y_min", "y_max", "data_version", "commit"}
    assert b["hidden"] == TINY["hidden"]
    assert b["features"] == FEATURES and b["targets"] == TARGETS
    for k in ("x_mean", "x_std", "y_mean", "y_std", "y_min", "y_max"):
        assert isinstance(b[k], torch.Tensor), k
    assert all(v.device.type == "cpu" for v in b["state_dict"].values())   # trap 3: saved from the CPU
    lo, hi = trained["train"][TARGETS].min().to_numpy(), trained["train"][TARGETS].max().to_numpy()
    np.testing.assert_allclose(b["y_min"].numpy(), lo)
    np.testing.assert_allclose(b["y_max"].numpy(), hi)
    assert isinstance(b["data_version"], str) and isinstance(b["commit"], str)


# --- the round trip -----------------------------------------------------------------------

def test_reload_in_this_process_gives_the_same_predictions(trained):
    new = tm.predict_bundle(trained["path"], trained["test"])
    for t in TARGETS:
        np.testing.assert_array_equal(new[t], trained["preds"][t])


def test_reload_in_a_fresh_process_gives_the_same_predictions(trained):
    """The file alone, in an interpreter that never saw the training run."""
    rows = trained["dir"] / "test.parquet"
    out = trained["dir"] / "preds.parquet"
    trained["test"].to_parquet(rows, index=False)
    code = (
        "import sys, pandas as pd; sys.path.insert(0, 'scripts'); "
        "import train_mlp as tm; from train_gbm import TARGETS; "
        f"df = pd.read_parquet({str(rows)!r}); p = tm.predict_bundle({str(trained['path'])!r}, df); "
        f"pd.DataFrame(p).to_parquet({str(out)!r}, index=False)"
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    fresh = pd.read_parquet(out)
    for t in TARGETS:
        np.testing.assert_array_equal(fresh[t].to_numpy(), trained["preds"][t])


def test_the_same_file_on_the_cpu_is_close(trained):
    """On the device it was trained on the difference is 0; on another device
    it is float32 rounding (week 2 measured ~1e-6 for the shipped model)."""
    new = tm.predict_bundle(trained["path"], trained["test"], device=torch.device("cpu"))
    worst = max(np.abs(new[t] - trained["preds"][t]).max() for t in TARGETS)
    assert worst < 1e-4
    if tm.DEVICE.type == "cpu":
        assert worst == 0.0


# --- the traps ----------------------------------------------------------------------------

def test_load_refuses_a_file_trained_on_other_columns(trained, tmp_path):
    b = torch.load(trained["path"], map_location="cpu", weights_only=True)
    b["features"] = b["features"][1:] + b["features"][:1]        # same names, other order
    bad = tmp_path / "rotated.pt"
    torch.save(b, bad)
    with pytest.raises(AssertionError, match="different columns"):
        tm.load_bundle(bad)


def test_the_standardiser_travels_with_the_weights(trained, tmp_path):
    """Trap 1: weights without the standardiser map z-scores to z-scores. The
    statistics come from the file, so altering them there must move the output."""
    b = torch.load(trained["path"], map_location="cpu", weights_only=True)
    b["x_mean"] = b["x_mean"] + 1.0
    shifted = tmp_path / "shifted.pt"
    torch.save(b, shifted)
    a = tm.predict_bundle(trained["path"], trained["test"])
    s = tm.predict_bundle(shifted, trained["test"])
    assert max(np.abs(a[t] - s[t]).max() for t in TARGETS) > 1e-3


def test_predict_bundle_clamp_uses_the_saved_range(trained):
    p = tm.predict_bundle(trained["path"], trained["test"], clamp=True)
    b = torch.load(trained["path"], map_location="cpu", weights_only=True)
    lo, hi = b["y_min"].numpy(), b["y_max"].numpy()
    for i, t in enumerate(TARGETS):
        assert p[t].min() >= lo[i] - 1e-6 and p[t].max() <= hi[i] + 1e-6


# --- check_bundles.py's own comparison ------------------------------------------------------

def test_check_bundles_script_reports_zero_on_its_own_file(trained, tmp_path, monkeypatch):
    """The script reads the dataset path from train_gbm.DATASET, so it is run
    in a copy of the repo layout where that path holds the synthetic frame,
    and an OOF file holds this network's predictions for fold 0."""
    import check_bundles
    from train_gbm import DATASET

    d = tmp_path / "repo"
    (d / DATASET).parent.mkdir(parents=True)
    (d / "configs").mkdir()
    (d / "configs" / "train.toml").write_bytes((ROOT / "configs" / "train.toml").read_bytes())
    dataset = pd.concat([trained["train"], trained["test"]], ignore_index=True)
    dataset.to_parquet(d / DATASET, index=False)
    oof = trained["test"][["airfoil", "re", "alpha", "fold"] + TARGETS].copy()
    for t in TARGETS:
        oof[f"{t}_pred"] = trained["preds"][t]
    oof.to_parquet(d / "oof.parquet", index=False)

    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_bundles.py"),
                        str(trained["dir"]), str(d / "oof.parquet")],
                       cwd=d, capture_output=True, text=True,
                       env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "scripts")})
    assert r.returncode == 0, r.stderr[-2000:]
    assert "fold 0" in r.stdout and "worst 0.000e+00" in r.stdout, r.stdout[-800:]
    assert check_bundles.KEY == ["airfoil", "re", "alpha"]
