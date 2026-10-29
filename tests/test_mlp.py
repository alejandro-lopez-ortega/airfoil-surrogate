"""The torch pipeline (scripts/train_mlp.py) on synthetic data, CPU, seconds.

The M3 gate was: `hidden=[]` is linear regression, so the whole path --
standardiser, tensors, minibatching, the loop, the inverse transform -- must
reproduce np.linalg.lstsq. That gate ran on fold 0 of the real dataset in
about a minute on the GPU. Here it runs on a synthetic frame in a few seconds
on the CPU, with the same code and the same settings (GATE_PARAMS).

Skipped wherever torch is not installed, so a CI job without torch still
passes; CI with the CPU build of torch runs it.
"""
from __future__ import annotations

import numpy as np
import pytest

#if torch can't be imported the whole file is skipped rather than failing
torch = pytest.importorskip("torch")

import cv_harness as cvh  # noqa: E402
import train_mlp as tm  # noqa: E402
from train_gbm import FEATURES, TARGETS, split_train_val  # noqa: E402

#small network for testing
TINY = dict(hidden=[16, 16], lr=3e-3, weight_decay=0.0, batch_size=256,
            max_epochs=60, patience=5)


@pytest.fixture(scope="module")
def split(dataset):
    test = dataset[dataset["fold"] == 0]
    train, val = split_train_val(dataset[dataset["fold"] != 0])
    return train, val, test


# --- Standardizer ---------------------------------------------------------------------

def test_standardizer_centres_scales_and_round_trips(split):
    train, val, _ = split
    sc = tm.Standardizer().fit(train)
    Xz = sc.transform_features(train)
    assert Xz.dtype == np.float32 and Xz.shape == (len(train), len(FEATURES))
    assert np.abs(Xz.mean(axis=0)).max() < 1e-4
    assert np.abs(Xz.std(axis=0) - 1).max() < 1e-4
    back = sc.inverse_transform_targets(sc.transform_targets(train))
    assert np.abs(back - train[TARGETS].to_numpy()).max() < 1e-4
    assert np.abs(sc.transform_features(val).mean(axis=0)).max() > 0      # fitted on train, not val


def test_standardizer_names_a_constant_column(split):
    train = split[0].copy()
    train["te_thickness"] = 0.0
    with pytest.raises(AssertionError, match="te_thickness"):
        tm.Standardizer().fit(train)
    train = split[0].copy()
    train["cm"] = 0.5
    with pytest.raises(AssertionError, match="cm"):
        tm.Standardizer().fit(train)


# --- build_mlp -------------------------------------------------------------------------------

def test_build_mlp_empty_is_a_bare_linear_layer():
    model = tm.build_mlp([])
    assert len(model) == 1 and isinstance(model[0], torch.nn.Linear)
    assert sum(p.numel() for p in model.parameters()) == len(FEATURES) * len(TARGETS) + len(TARGETS)
    deep = tm.build_mlp([8, 4])
    assert [type(m).__name__ for m in deep] == ["Linear", "SiLU", "Linear", "SiLU", "Linear"]
    assert deep[-1].out_features == len(TARGETS)


# --- the lstsq gate, on the CPU -----------------------------------------------------------

def test_linear_gate_torch_reproduces_lstsq(split):
    train, _, test = split
    sc = tm.Standardizer().fit(train)
    Xz_tr, yz_tr, Xz_te = (sc.transform_features(train), sc.transform_targets(train),
                            sc.transform_features(test))
    model = tm.build_mlp(tm.GATE_PARAMS["hidden"]).to(tm.DEVICE)
    # Same lr, epochs and schedule as the real gate. The batch is smaller
    # because this frame is ~70x smaller than fold 0's training set and the
    # optimiser needs steps, not epochs: 300 epochs of 4 batches is 1,200
    # steps, which leaves cm a few percent short; 300 x 27 lands within 0.1%.
    p = dict(tm.GATE_PARAMS, batch_size=128)
    tm.train_plain(model, tm.to_tensor(Xz_tr), tm.to_tensor(yz_tr),
                   lr=p["lr"], weight_decay=p["weight_decay"], batch_size=p["batch_size"],
                   max_epochs=p["max_epochs"], cosine=p["cosine"], log_every=0)
    torch_z = tm.predict(model, tm.to_tensor(Xz_te))
    lstsq_z = tm.lstsq_reference(Xz_tr, yz_tr, Xz_te)
    y_t = sc.inverse_transform_targets(torch_z)
    y_l = sc.inverse_transform_targets(lstsq_z)
    truth = test[TARGETS].to_numpy()
    mae_t = np.abs(y_t - truth).mean(axis=0)
    mae_l = np.abs(y_l - truth).mean(axis=0)
    worst = np.abs(mae_t / mae_l - 1).max()
    assert worst < 0.01, f"torch MAE off lstsq by {worst:.2%} (the M3 gate asks < 1%)"
    assert np.abs(torch_z - lstsq_z).max() < 0.05, "z-space predictions disagree with lstsq"


# --- early stopping: the contract and the restore ------------------------------------------

def test_early_stopping_contract_and_restore(split):
    train, val, _ = split
    sc = tm.Standardizer().fit(train)
    X_tr, y_tr = tm.to_tensor(sc.transform_features(train)), tm.to_tensor(sc.transform_targets(train))
    X_val, y_val = tm.to_tensor(sc.transform_features(val)), tm.to_tensor(sc.transform_targets(val))
    torch.manual_seed(0)
    model = tm.build_mlp(TINY["hidden"]).to(tm.DEVICE)
    hist = tm.train_early_stopping(model, X_tr, y_tr, X_val, y_val,
                                   lr=TINY["lr"], weight_decay=0.0, batch_size=TINY["batch_size"],
                                   max_epochs=TINY["max_epochs"], patience=TINY["patience"],
                                   log_every=0)
    best_epoch = tm._check_history(hist, TINY["patience"], TINY["max_epochs"])
    best = float(hist[tm.STOP_METRIC].min())
    assert hist["epoch"].tolist() == list(range(1, len(hist) + 1))
    if len(hist) < TINY["max_epochs"]:
        assert len(hist) == best_epoch + TINY["patience"]
    after = tm.evaluate(model, X_val, y_val)[tm.STOP_METRIC]
    assert after == pytest.approx(best, rel=1e-5), "the model does not hold the best epoch's weights"


# --- fit_predict_mlp through the harness ----------------------------------------------------

def test_fit_predict_mlp_through_run_fold_is_finite_and_reproducible(dataset):
    def mlp(train, val, test):
        return tm.fit_predict_mlp(train, val, test, seed=0, params=TINY)
    oof1, diag = cvh.run_fold(dataset, 0, mlp)
    oof2, _ = cvh.run_fold(dataset, 0, mlp)
    assert "epoch" in diag.columns and diag["fold"].eq(0).all()
    for t in TARGETS:
        assert np.isfinite(oof1[f"{t}_pred"]).all()
        np.testing.assert_array_equal(oof1[f"{t}_pred"], oof2[f"{t}_pred"])   # same seed, same bits
    # original units, not z-units: the predictions sit in cl's range and a
    # network this small still beats predicting the training mean
    train = dataset[dataset["fold"] != 0]
    e_mlp = np.abs(oof1["cl_pred"] - oof1["cl"]).mean()
    e_mean = np.abs(train["cl"].mean() - oof1["cl"]).mean()
    assert e_mlp < 0.5 * e_mean


def test_clamp_keeps_predictions_inside_the_training_range(split):
    train, val, test = split
    preds, _ = tm.fit_predict_mlp(train, val, test, seed=0, params=TINY, clamp=True)
    lo, hi = train[TARGETS].min(), train[TARGETS].max()
    for t in TARGETS:
        assert preds[t].min() >= lo[t] - 1e-6 and preds[t].max() <= hi[t] + 1e-6
