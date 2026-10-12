"""
The five-fold protocol, with the model passed in.

Session A, M3 week 2. Week 1's run_cv.py had LightGBM written into run_fold.
The MLP has to be scored by the SAME split, the SAME validation carve-out, the
SAME floor and the SAME assertions -- and "the same" should mean the same lines
of code, not a careful copy of them. A copy drifts. So the protocol lives here
and a model is just a function:

    fit_predict(train, val, test) -> (preds, diag)

      preds   {target: 1-D array aligned with test's row order}, one entry per
              TARGETS, in ORIGINAL target units (cl, log10_cd, cm). If the
              model standardised anything internally, it undoes that before
              returning. The harness never sees a z-score.
      diag    optional DataFrame of whatever the model wants kept: feature
              gains for the GBM, per-epoch loss curves for the MLP. The harness
              stamps it with the fold and stacks it. None is fine.

The model never learns which fold it is in and never sees a test label it
could use: `test` is handed over for its FEATURES. (It carries the targets too,
because it is a slice of the dataset. Nothing here can stop a model reading
them. The sweep script in Session E is stricter -- it never loads the test
fold at all.)

The refactor gate, and the reason to trust any of this: `--model gbm` through
this harness must reproduce results/m3_oof_v1.parquet EXACTLY. LightGBM is
deterministic and nothing about the procedure changed, so
pd.testing.assert_frame_equal passes or something moved that should not have.

split_train_val and compute_floor are imported from train_gbm.py rather than
moved, so week 1's script stays as committed. M4 is when they move into the
package.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from train_gbm import TARGETS, split_train_val, compute_floor

N_FOLDS = 5

# Everything analyze_cv.py stratifies by. Same list, same order as week 1, so
# the OOF schema is identical across models and the analysis scripts cannot
# tell which model wrote the file.
OOF_META = [
    "airfoil", "re", "alpha", "fold", "cl_zigzag", "cd_zigzag",
    "post_stall", "sweep_reaches_stall", "converged_via",
    "fit_max_dy", "norm_rotation_deg",
]

Preds = dict[str, np.ndarray]
FitPredict = Callable[
    [pd.DataFrame, pd.DataFrame, pd.DataFrame],
    tuple[Preds, Optional[pd.DataFrame]],
]


def _check_preds(preds: Preds, n_test: int, fold: int) -> None:
    """A model's output is untrusted until it has the right shape.

    Cheap, and aimed at the MLP: a diverged network returns NaN, a (n, 1)
    tensor broadcasts into an (n, n) error matrix without complaint, and
    predictions made on a shuffled loader come back in the wrong order with
    the right length. The last one this cannot catch -- only the hidden=[]
    gate in Session B can -- but the first two die here instead of turning
    into a strange MAE an hour later.
    """
    missing = [t for t in TARGETS if t not in preds]
    assert not missing, f"fold {fold}: no predictions for {missing}"
    for t in TARGETS:
        p = np.asarray(preds[t])
        assert p.shape == (n_test,), (
            f"fold {fold}, {t}: shape {p.shape}, expected ({n_test},) -- "
            f"a (n, 1) array here is the classic; .ravel() it in the model"
        )
        assert np.isfinite(p).all(), (
            f"fold {fold}, {t}: {(~np.isfinite(p)).sum():,} non-finite predictions"
        )


def run_fold(df: pd.DataFrame, fold: int, fit_predict: FitPredict,
             model_dir: Optional[Path] = None) -> tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Train on the other four folds, predict this one. Returns (oof, diag)."""
    test = df[df["fold"] == fold]
    trainval = df[df["fold"] != fold]
    train, val = split_train_val(trainval)

    assert not set(train["airfoil"]) & set(test["airfoil"]), "train/test overlap"
    assert not set(val["airfoil"]) & set(test["airfoil"]), "val/test overlap"
    assert not set(train["airfoil"]) & set(val["airfoil"]), "train/val overlap"

    oof = test[OOF_META + TARGETS].copy()

    # The floor is part of the protocol, not of any model: computed here, from
    # `train` only, identically for everyone.
    floor_preds = compute_floor(train, test)

    if model_dir is None:
        preds, diag = fit_predict(train, val, test)
    else:
        # the model saves itself; only the file name tells it which fold this is
        preds, diag = fit_predict(train, val, test, save_to=Path(model_dir) / f"fold{fold}")
    _check_preds(preds, len(test), fold)

    for target in TARGETS:
        oof[f"{target}_pred"] = np.asarray(preds[target])
        oof[f"{target}_floor"] = floor_preds[target]
        mae = np.mean(np.abs(oof[f"{target}_pred"] - oof[target]))
        floor_mae = np.mean(np.abs(oof[f"{target}_floor"] - oof[target]))
        print(f"  {target:<10} MAE {mae:.5f}   floor {floor_mae:.5f}")

    if diag is not None:
        diag = diag.copy()
        diag.insert(0, "fold", fold)

    return oof, diag


def run_cv(df: pd.DataFrame, fit_predict: FitPredict,
           folds: Optional[list[int]] = None,
           model_dir: Optional[Path] = None) -> tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """All requested folds, stitched. Asserts completeness when all five ran."""
    folds = list(range(N_FOLDS)) if folds is None else sorted(folds)
    oofs, diags = [], []
    t0 = time.perf_counter()

    for fold in folds:
        print(f"fold {fold}  ({time.perf_counter() - t0:.0f}s elapsed)")
        oof, diag = run_fold(df, fold, fit_predict, model_dir)
        oofs.append(oof)
        if diag is not None:
            diags.append(diag)

    oof = pd.concat(oofs, ignore_index=True)
    diag = pd.concat(diags, ignore_index=True) if diags else None

    assert oof.groupby(["airfoil", "re", "alpha"]).size().max() == 1, \
        "a row was predicted more than once"
    if folds == list(range(N_FOLDS)):
        # Every row predicted exactly once. If this fails, a fold was skipped
        # or an airfoil landed in two folds -- either way the CV is not what
        # it says.
        assert len(oof) == len(df), f"{len(oof)} oof rows vs {len(df)} dataset rows"

    print(f"\n{time.perf_counter() - t0:.0f}s total")
    return oof, diag


def summarize(oof: pd.DataFrame, label: str) -> None:
    """The same closing printout for every model."""
    print(f"\nout-of-fold MAE, {len(oof):,} rows:")
    for target in TARGETS:
        err = np.abs(oof[f"{target}_pred"] - oof[target])
        floor_err = np.abs(oof[f"{target}_floor"] - oof[target])
        print(f"  {target:<10} {label} {err.mean():.5f}   floor {floor_err.mean():.5f}"
              f"   ratio {floor_err.mean() / err.mean():.2f}")

    print("\nper-fold cl MAE:")
    per_fold = (oof.assign(e=np.abs(oof["cl_pred"] - oof["cl"]))
                   .groupby("fold")["e"].mean())
    print(per_fold.to_string())
