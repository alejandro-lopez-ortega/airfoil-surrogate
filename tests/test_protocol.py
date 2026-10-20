"""The five-fold protocol on a synthetic frame: the split, the floor, the
scorer, the harness's own assertions, and the lift-curve slope check.

Nothing here trains a model. The point is that the procedure every M3 number
went through still does what it says after a refactor: airfoils never straddle
a split, the floor is the training mean of the right cell, a model's output is
rejected when its shape is wrong, and every row is predicted exactly once.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import cv_harness as cvh
from analyze_cv import lift_curve_slopes
from train_gbm import TARGETS, VAL_FRACTION, compute_floor, metrics, split_train_val

# --- split_train_val ---------------------------------------------------------------

def test_split_is_by_airfoil_disjoint_and_complete(dataset):
    trainval = dataset[dataset["fold"] != 0]
    train, val = split_train_val(trainval)
    a_tr, a_val = set(train["airfoil"]), set(val["airfoil"])
    assert not (a_tr & a_val)
    assert a_tr | a_val == set(trainval["airfoil"])
    assert len(train) + len(val) == len(trainval)
    n = trainval["airfoil"].nunique()
    assert len(a_val) == round(n * VAL_FRACTION)


def test_split_is_seeded(dataset):
    trainval = dataset[dataset["fold"] != 0]
    v1 = set(split_train_val(trainval)[1]["airfoil"])
    v2 = set(split_train_val(trainval)[1]["airfoil"])
    v3 = set(split_train_val(trainval, seed=1)[1]["airfoil"])
    assert v1 == v2 and v1 != v3


# --- compute_floor ---------------------------------------------------------------------

def test_floor_is_the_training_mean_of_each_cell(dataset):
    train = dataset[dataset["fold"] != 0]
    test = dataset[dataset["fold"] == 0]
    floor = compute_floor(train, test)
    means = train.groupby(["re", "alpha"])[TARGETS].mean()
    expect = means.loc[list(zip(test["re"], test["alpha"]))]
    for t in TARGETS:
        assert floor[t].shape == (len(test),)
        np.testing.assert_allclose(floor[t], expect[t].to_numpy())


def test_floor_refuses_an_empty_cell(dataset):
    train = dataset[(dataset["fold"] != 0) & (dataset["alpha"] != 0.0)]
    test = dataset[dataset["fold"] == 0]
    with pytest.raises(AssertionError, match="No training data"):
        compute_floor(train, test)


# --- metrics --------------------------------------------------------------------------------

def test_metrics_perfect_predictions_and_cd_in_original_units(dataset):
    test = dataset[dataset["fold"] == 0]
    perfect = {t: test[t].to_numpy() for t in TARGETS}
    m = metrics(test, perfect, "x")
    assert set(m["target"]) == set(TARGETS) | {"cd (original units)"}
    assert (m["mae"] == 0).all() and (m["rmse"] == 0).all()
    off = {t: test[t].to_numpy() + (1.0 if t == "log10_cd" else 0.0) for t in TARGETS}
    m = metrics(test, off, "x").set_index("target")
    assert m.loc["log10_cd", "mae"] == pytest.approx(1.0)
    cd = 10 ** test["log10_cd"].to_numpy()
    assert m.loc["cd (original units)", "mae"] == pytest.approx(np.mean(9 * cd))


# --- the harness ----------------------------------------------------------------------------

def _floor_model(train, val, test):
    """A 'model' that returns the floor, so oof *_pred must equal *_floor."""
    return compute_floor(train, test), None


def test_run_fold_schema_and_floor_model(dataset, capsys):
    oof, diag = cvh.run_fold(dataset, 0, _floor_model)
    assert diag is None
    expect = cvh.OOF_META + TARGETS + [f"{t}_{k}" for t in TARGETS for k in ("pred", "floor")]
    assert set(oof.columns) == set(expect)
    assert len(oof) == (dataset["fold"] == 0).sum()
    for t in TARGETS:
        np.testing.assert_array_equal(oof[f"{t}_pred"], oof[f"{t}_floor"])
    assert "MAE" in capsys.readouterr().out


def test_run_cv_predicts_every_row_exactly_once(dataset):
    oof, _ = cvh.run_cv(dataset, _floor_model)
    assert len(oof) == len(dataset)
    assert oof.groupby(["airfoil", "re", "alpha"]).size().max() == 1
    assert set(oof["fold"]) == set(range(cvh.N_FOLDS))


def test_run_cv_subset_of_folds(dataset):
    oof, _ = cvh.run_cv(dataset, _floor_model, folds=[2, 0])
    assert set(oof["fold"]) == {0, 2}


def test_diag_is_stamped_with_the_fold(dataset):
    def model(train, val, test):
        return compute_floor(train, test), pd.DataFrame({"epoch": [1, 2]})
    oof, diag = cvh.run_cv(dataset, model, folds=[1, 3])
    assert list(diag.columns)[0] == "fold" and sorted(diag["fold"].unique()) == [1, 3]


def test_check_preds_rejects_missing_nan_and_column_vectors():
    n = 7
    good = {t: np.zeros(n) for t in TARGETS}
    cvh._check_preds(good, n, 0)
    with pytest.raises(AssertionError, match="no predictions"):
        cvh._check_preds({"cl": np.zeros(n)}, n, 0)
    bad = dict(good, cm=np.full(n, np.nan))
    with pytest.raises(AssertionError, match="non-finite"):
        cvh._check_preds(bad, n, 0)
    column = dict(good, cl=np.zeros((n, 1)))
    with pytest.raises(AssertionError, match=r"\(n, 1\)"):
        cvh._check_preds(column, n, 0)
    with pytest.raises(AssertionError, match="shape"):
        cvh._check_preds(good, n + 1, 0)


# --- lift_curve_slopes ---------------------------------------------------------------------

def test_lift_curve_slopes_recovers_the_true_slope(dataset):
    base = dataset[["airfoil", "re", "alpha", "cl"]]
    s = lift_curve_slopes(base.assign(cl_pred=base["cl"] * 1.1))
    assert set(s.columns) == {"airfoil", "re", "slope_true", "slope_pred"}
    assert len(s) == dataset["airfoil"].nunique() * dataset["re"].nunique()
    # the synthetic frame's slope is 0.11/deg plus a small quadratic term and noise
    assert np.median(s["slope_true"]) == pytest.approx(0.114, abs=0.01)
    assert np.abs(s["slope_true"] - 0.114).max() < 0.05
    np.testing.assert_allclose(s["slope_pred"], 1.1 * s["slope_true"])
