"""scripts/run_cv.py without the data: the model factory, the output names,
the linear baseline, the headline numbers, and the run index (show_runs.py)
on a throwaway MLflow store.

run_cv.py imports lightgbm and mlflow at module level, so this file does too;
neither needs a GPU. Nothing here touches mlflow.db in the repo: the store
test points MLflow at a temporary folder.
"""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd
import pytest

import cv_harness as cvh
import run_cv
import train_config as tc
from train_gbm import TARGETS, compute_floor
from versions import DATA_VERSION, versioned

# --- make_fit_predict --------------------------------------------------------------

def test_make_fit_predict_builds_each_kind_from_its_table():
    gbm = run_cv.make_fit_predict("gbm")
    assert isinstance(gbm, functools.partial) and gbm.func is run_cv.fit_predict_gbm
    assert gbm.keywords["params"]["random_state"] == tc.PROTOCOL["seed"]
    assert gbm.keywords["params"]["num_leaves"] == tc.model_config("gbm")["params"]["num_leaves"]
    assert run_cv.make_fit_predict("linear") is run_cv.fit_predict_linear
    mlp = run_cv.make_fit_predict("mlp_tuned_clamp")      # torch is not imported until called
    assert callable(mlp) and mlp is not run_cv.fit_predict_linear


def test_make_fit_predict_refuses_an_unknown_kind(monkeypatch):
    monkeypatch.setitem(tc.MODELS, "svm", {"kind": "svm"})
    with pytest.raises(ValueError, match="kind 'svm'"):
        run_cv.make_fit_predict("svm")


# --- default_paths ---------------------------------------------------------------------

def test_default_paths_keep_week_1_names_for_the_gbm():
    assert run_cv.default_paths("gbm", None) == (versioned("m3_oof", "parquet"),
                                                 versioned("m3_gain", "csv"))
    oof, diag = run_cv.default_paths("mlp_tuned", None)
    assert oof.name == f"m3_oof_mlp_tuned_{DATA_VERSION}.parquet"
    assert diag.name == f"m3_diag_mlp_tuned_{DATA_VERSION}.csv"
    oof, _ = run_cv.default_paths("gbm", [2, 0])
    assert oof.name == f"m3_oof_gbm_folds02_{DATA_VERSION}.parquet"


# --- the linear baseline ------------------------------------------------------------------

def test_linear_baseline_through_the_harness(dataset):
    oof1, diag = cvh.run_fold(dataset, 0, run_cv.fit_predict_linear)
    oof2, _ = cvh.run_fold(dataset, 0, run_cv.fit_predict_linear)
    assert diag is None
    for t in TARGETS:
        assert np.isfinite(oof1[f"{t}_pred"]).all()
        np.testing.assert_array_equal(oof1[f"{t}_pred"], oof2[f"{t}_pred"])   # least squares
    # the synthetic cl carries a camber term linear in the CST weights, so the
    # linear shift must remove most of the floor's cl error
    e_lin = np.abs(oof1["cl_pred"] - oof1["cl"]).mean()
    e_floor = np.abs(oof1["cl_floor"] - oof1["cl"]).mean()
    assert e_lin < 0.5 * e_floor


def test_linear_baseline_fits_on_train_only(dataset):
    """Dropping val must not change the fit: the baseline never looks at it."""
    from train_gbm import split_train_val
    test = dataset[dataset["fold"] == 0]
    train, val = split_train_val(dataset[dataset["fold"] != 0])
    a, _ = run_cv.fit_predict_linear(train, val, test)
    b, _ = run_cv.fit_predict_linear(train, val.iloc[:0], test)
    for t in TARGETS:
        np.testing.assert_array_equal(a[t], b[t])


# --- headline ------------------------------------------------------------------------------

def test_headline_is_the_readme_table(dataset):
    test = dataset[dataset["fold"] == 0]
    oof = test[["airfoil", "re", "alpha", "fold"] + TARGETS].copy()
    floor = compute_floor(dataset[dataset["fold"] != 0], test)
    for t in TARGETS:
        oof[f"{t}_pred"] = floor[t]
    h = run_cv.headline(oof)
    assert set(h) == {"cl_mae", "log10_cd_mae", "cm_mae", "cd_mae"}
    for t in TARGETS:
        assert h[f"{t}_mae"] == pytest.approx(np.abs(oof[f"{t}_pred"] - oof[t]).mean())
    assert h["cd_mae"] == pytest.approx(
        np.abs(10 ** oof["log10_cd_pred"] - 10 ** oof["log10_cd"]).mean())


# --- the run index, on a throwaway store -----------------------------------------------------

def test_show_runs_reads_back_a_recorded_run(tmp_path, monkeypatch, capsys):
    mlflow = pytest.importorskip("mlflow")
    import show_runs

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setattr(show_runs, "TRACKING_URI", uri)
    monkeypatch.chdir(tmp_path)                       # mlruns/ lands here, not in the repo
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(f"cv_{DATA_VERSION}")
    with mlflow.start_run(run_name="linear"):
        mlflow.log_params({"model": "linear", "folds": "all"})
        mlflow.log_metrics({"cl_mae": 0.08509, "cd_mae": 0.005923, "cm_mae": 0.01321,
                            "seconds": 3.3})
        mlflow.set_tags({"git_dirty": False, "mlflow.source.git.commit": "a925f83deadbeef"})
    with mlflow.start_run(run_name="mlp_tuned_folds0"):
        mlflow.log_params({"model": "mlp_tuned", "folds": "0"})
        mlflow.log_metrics({"cl_mae": 0.03334, "cd_mae": 0.001829, "cm_mae": 0.004493,
                            "seconds": 39.8})
        mlflow.set_tags({"git_dirty": True, "mlflow.source.git.commit": "a925f83deadbeef"})

    monkeypatch.setattr("sys.argv", ["show_runs.py"])
    show_runs.main()
    out = capsys.readouterr().out
    assert "linear" in out and "mlp_tuned_folds0" in out
    assert "0.08509" in out and "a925f83" in out and "FINISHED" in out

    monkeypatch.setattr("sys.argv", ["show_runs.py", "--full"])
    show_runs.main()
    out = capsys.readouterr().out
    assert "linear" in out and "mlp_tuned_folds0" not in out


def test_show_runs_says_so_when_the_store_is_empty(tmp_path, monkeypatch):
    pytest.importorskip("mlflow")
    import show_runs

    monkeypatch.setattr(show_runs, "TRACKING_URI", f"sqlite:///{tmp_path / 'empty.db'}")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["show_runs.py"])
    with pytest.raises(SystemExit, match="no runs recorded"):
        show_runs.main()


# --- the schema the OOF files share ---------------------------------------------------------

def test_oof_meta_is_the_week_1_list():
    assert cvh.OOF_META == [
        "airfoil", "re", "alpha", "fold", "cl_zigzag", "cd_zigzag",
        "post_stall", "sweep_reaches_stall", "converged_via",
        "fit_max_dy", "norm_rotation_deg",
    ]
    assert pd.Index(cvh.OOF_META).is_unique
