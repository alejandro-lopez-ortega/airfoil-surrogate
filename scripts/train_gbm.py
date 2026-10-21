"""
The floor, then the first GBM. Fold 0 only.

Session D, M3 week 1. Two models on the same held-out airfoils:

  floor  per-(re, alpha) mean over the TRAINING airfoils. Knows the shape of
         an average polar and nothing about geometry. This is what "the model
         learned something from the airfoil" is measured against -- an R^2 of
         0.99 against no baseline tells nobody anything.
  gbm    LightGBM, near-default, one regressor per target.

Both scored by the same function on the same rows, or the comparison is
decoration.

    uv run scripts/train_gbm.py                 # fold 0
    uv run scripts/train_gbm.py --fold 2

Writes results/m3_fold0_<DATA_VERSION>.md (see versions.py).
"""

from __future__ import annotations

import argparse
import subprocess

import lightgbm as lgb
import numpy as np
import pandas as pd

from train_config import PROTOCOL, model_config

# The dataset version and every versioned path live in versions.py. DATASET and
# RESULTS are re-exported from here because the other scripts import them from
# this module.
from versions import DATA_VERSION, DATASET, RESULTS, versioned  # noqa: F401

CST_COLS = [f"u{i}" for i in range(8)] + [f"l{i}" for i in range(8)] + \
           ["le_weight", "te_thickness"]
FEATURES = CST_COLS + ["log10_re", "alpha"]
TARGETS = ["cl", "log10_cd", "cm"]

VAL_FRACTION = PROTOCOL["val_fraction"]
SEED = PROTOCOL["seed"]

# Near-default on purpose. Hyperparameter search is week 2 at the earliest,
# and tuning before you know the floor is how you spend a day moving a number
# that was never the bottleneck.
_GBM = model_config("gbm")
GBM_PARAMS = dict(_GBM["params"], random_state=SEED)
EARLY_STOPPING_ROUNDS = _GBM["early_stopping_rounds"]


def split_train_val(trainval: pd.DataFrame, val_fraction: float = VAL_FRACTION,
                    seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carve a validation set out of the training folds, BY AIRFOIL.

    Return (train, val) as two frames whose airfoil sets are disjoint.

    Same trap as the outer split, one level down: early stopping picks the
    iteration count by looking at validation error, so if an airfoil has rows
    in both train and val, the stopping point is chosen against rows the model
    effectively already saw. The test fold stays untouched either way, but the
    model you carry into it is the wrong one.

    Do NOT reuse another fold as validation -- fold k is test in run k, and
    you want the same procedure in every run.

    `trainval` already excludes the test fold. Roughly 1290 airfoils in,
    about 1032 train and 258 val out.
    """
    airfoils = trainval["airfoil"].unique()
    rng = np.random.default_rng(seed=seed)
    #number of elements to shuffle
    n = len(airfoils)
    n_val = int(round(n * val_fraction))
    perm = rng.permutation(airfoils)
    val_airfoils, train_airfoils = perm[:n_val], perm[n_val:]
    train = trainval[trainval["airfoil"].isin(train_airfoils)].copy()
    val = trainval[trainval["airfoil"].isin(val_airfoils)].copy()

    return train, val

def compute_floor(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    """Predict every test row with the training mean at its (re, alpha).

    Return {target: array aligned with test.index} for each of TARGETS.

    This is the honest baseline: it captures everything about a polar that is
    NOT geometry -- the lift curve slope, where drag bottoms out, how cm sits
    -- and nothing else. A GBM that ties it has learned the average airfoil.

    Every (re, alpha) cell will be populated: all 5 Re and 41 alpha are
    requested for every airfoil, and ~1290 training airfoils means no cell is
    empty even after the converged filter. Assert that rather than assume it.
    """
    floor = {}
    for target in TARGETS:
        floor[target] = np.zeros(len(test))
    for re in test["re"].unique():
        for alpha in test["alpha"].unique():
            mask_train = (train["re"] == re) & (train["alpha"] == alpha)
            mask_test = (test["re"] == re) & (test["alpha"] == alpha)
            assert mask_train.any(), f"No training data for Re={re}, alpha={alpha}"
            for target in TARGETS:
                mean_value = train.loc[mask_train, target].mean()
                floor[target][mask_test] = mean_value
    return floor


def metrics(test: pd.DataFrame, preds: dict[str, np.ndarray], label: str) -> pd.DataFrame:
    """MAE and RMSE per target. cd reported in original units as well as log.

    The log-space number is what the model optimised; the original-units
    number is what anyone using the surrogate actually cares about. They are
    different quantities and both belong in the table.

    One row per model-target pair, with mae and rms as columns
    """
    rows = []
    
    for target in TARGETS:
        y_true = test[target].to_numpy()
        y_pred = preds[target]
        err = y_pred - y_true
        rows.append({
            "model": label,
            "target": target,
            "mae": np.mean(np.abs(err)),
            "rmse": np.sqrt(np.mean(err**2)),
        })
        if target == "log10_cd":
            cd_true, cd_pred = 10**y_true, 10**y_pred
            cd_err = cd_pred - cd_true
            rows.append({
                "model": label,
                "target": "cd (original units)",
                "mae": np.mean(np.abs(cd_err)),
                "rmse": np.sqrt(np.mean(cd_err**2)),
            })
    return pd.DataFrame(rows)


def train_gbm(train: pd.DataFrame, val: pd.DataFrame,
              test: pd.DataFrame) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """One regressor per target. Early stopping on val, predictions on test."""
    preds, best_iters = {}, {}
    #loop exists because lightGBM are single-output regressors. One model for cl, one for cd, etc.
    for target in TARGETS:
        #**UNPACKS the model parameters and initializes the LightGBM regressor for the current target
        model = lgb.LGBMRegressor(**GBM_PARAMS)
        #fit the model on the training data with early stopping based on the validation set
        #arguments: train[FEATURES] -> X
        #train[target] -> y
        # val[FEATURES] -> X_val
        # val[target] -> y_val
        #EARLY STOPPING ROUNDS: number of consecutive trees fail to improve the validation metric before stopping training
        model.fit(
            train[FEATURES], train[target],
            eval_X=val[FEATURES], eval_y=val[target],
            eval_metric="l2",
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
        )
        #store the predictions for the current target in the preds dictionary
        preds[target] = model.predict(test[FEATURES])
        #how many trees it actually kept after early stopping
        best_iters[target] = model.best_iteration_
        #gains totals how much each feature contributed to the model's predictions
        gain = pd.Series(model.booster_.feature_importance("gain"), index=FEATURES)
        print(f"\n{target}: stopped at {model.best_iteration_} trees")
        print(gain.nlargest(5).to_string())
    return preds, best_iters


def git_hash() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    args = ap.parse_args()

    #read the dataset in parquet format
    df = pd.read_parquet(DATASET)
    #split the dataset into test and trainval based on the fold argument
    test = df[df["fold"] == args.fold]
    #the remaining data is used for training and validation
    trainval = df[df["fold"] != args.fold]

    #split the trainval set into train and validation sets
    train, val = split_train_val(trainval)

    #verify that there is no overlap between train, validation, and test sets
    assert not set(train["airfoil"]) & set(val["airfoil"]), "train/val airfoil overlap"
    assert not set(train["airfoil"]) & set(test["airfoil"]), "train/test airfoil overlap"
    assert not set(val["airfoil"]) & set(test["airfoil"]), "val/test airfoil overlap"

    print(f"fold {args.fold}   "
          f"train {len(train):,} rows / {train['airfoil'].nunique()} airfoils   "
          f"val {len(val):,} / {val['airfoil'].nunique()}   "
          f"test {len(test):,} / {test['airfoil'].nunique()}")

    #compute the floor predictions and train the GBM model
    floor_preds = compute_floor(train, test)

    gbm_preds, best_iters = train_gbm(train, val, test)
    #metrics is a function that returns a DataFrame with evaluation metrics for the predictions
    #table has one row per model-target pair, with mae and rmse as columns
    table = pd.concat([
        metrics(test, floor_preds, "floor"),
        metrics(test, gbm_preds, "gbm"),
    ], ignore_index=True)

    #pivot the table to have models as columns and metrics as multi-level index
    wide = table.pivot(index="target", columns="model", values=["mae", "rmse"])
    wide[("ratio", "mae")] = wide[("mae", "floor")] / wide[("mae", "gbm")]

    print(f"\n{wide.to_string()}")
    print("\nratio = how many times better than the floor. On cl this should be "
          "order 10. If it is near 1, the geometry is not reaching the model -- "
          "check the airfoil join before touching hyperparameters.")

    diag = test[["re", "post_stall", "cl_zigzag"]].copy()
    diag["abs_err"] = np.abs(gbm_preds["cl"] - test["cl"].to_numpy())
    print(diag.groupby("post_stall")["abs_err"].agg(["mean", "count"]))
    print(diag.groupby("re")["abs_err"].agg(["mean", "count"]))
    print(diag.groupby(pd.qcut(diag["cl_zigzag"], 5))["abs_err"].mean())

    RESULTS.mkdir(exist_ok=True)
    out = versioned(f"m3_fold{args.fold}", "md")
    out.write_text(
        f"# M3 fold {args.fold}: floor vs GBM\n\n"
        f"- commit: `{git_hash()}`\n"
        f"- dataset: `{DATASET}` ({len(df):,} rows)\n"
        f"- folds: `configs/m3_folds_v1.csv`\n"
        f"- test: {len(test):,} rows / {test['airfoil'].nunique()} airfoils\n"
        f"- train: {len(train):,} / {train['airfoil'].nunique()}, "
        f"val: {len(val):,} / {val['airfoil'].nunique()}\n"
        f"- params: `{GBM_PARAMS}`, early stopping {EARLY_STOPPING_ROUNDS}\n"
        f"- trees used: {best_iters}\n\n"
        f"{wide.to_markdown()}\n"
    )
    print(f"\nwrote {out}")

    oof = test[["airfoil", "re", "alpha", "fold"] + TARGETS].copy()
    for t in TARGETS:
        oof[f"{t}_pred"] = gbm_preds[t]
        oof[f"{t}_floor"] = floor_preds[t]
    oof.to_parquet(versioned(f"m3_oof_fold{args.fold}", "parquet"), index=False)


if __name__ == "__main__":
    main()