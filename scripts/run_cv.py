"""
Five folds, out-of-fold predictions for every row.

Session E, part 1. Runs the Session D pipeline five times, each holding out a
different fold, and stitches the test predictions together. Every row ends up
predicted exactly once, by a model that never saw its airfoil.

Reuses train_gbm.py unchanged -- same split, same floor, same params -- so
fold 0 reproduces Tuesday's numbers exactly. If it doesn't, something moved
that shouldn't have.

    uv run scripts/run_cv.py

~15 min on CPU. Writes results/m3_oof_v1.parquet (~295k rows) and
results/m3_gain_v1.csv.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

# scripts/ is on sys.path when run this way, so this imports the Session D
# functions rather than duplicating them.
from train_gbm import (
    DATASET, RESULTS, FEATURES, TARGETS, GBM_PARAMS, EARLY_STOPPING_ROUNDS,
    split_train_val, compute_floor, git_hash,
)

import lightgbm as lgb

N_FOLDS = 5


def run_fold(df: pd.DataFrame, fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on the other four folds, predict this one.

    Returns (oof_rows, gain_rows) for this fold.
    """
    test = df[df["fold"] == fold]
    trainval = df[df["fold"] != fold]
    train, val = split_train_val(trainval)

    assert not set(train["airfoil"]) & set(test["airfoil"]), "train/test overlap"
    assert not set(val["airfoil"]) & set(test["airfoil"]), "val/test overlap"
    assert not set(train["airfoil"]) & set(val["airfoil"]), "train/val overlap"

    oof = test[["airfoil", "re", "alpha", "fold", "cl_zigzag", "cd_zigzag",
                "post_stall", "sweep_reaches_stall", "converged_via",
                "fit_max_dy", "norm_rotation_deg"] + TARGETS].copy()

    floor_preds = compute_floor(train, test)
    gain_rows = []

    for target in TARGETS:
        model = lgb.LGBMRegressor(**GBM_PARAMS)
        model.fit(
            train[FEATURES], train[target],
            eval_X=val[FEATURES], eval_y=val[target],
            eval_metric="l2",
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
        )
        oof[f"{target}_pred"] = model.predict(test[FEATURES])
        oof[f"{target}_floor"] = floor_preds[target]

        gain = pd.Series(model.booster_.feature_importance("gain"), index=FEATURES)
        gain_rows.append(
            gain.rename("gain").to_frame()
            .assign(fold=fold, target=target, trees=model.best_iteration_)
            .rename_axis("feature").reset_index()
        )

        mae = np.mean(np.abs(oof[f"{target}_pred"] - oof[target]))
        print(f"  {target:<10} {model.best_iteration_:>6} trees   MAE {mae:.5f}")

    return oof, pd.concat(gain_rows, ignore_index=True)


def main() -> None:
    df = pd.read_parquet(DATASET)
    print(f"{len(df):,} rows  {df['airfoil'].nunique()} airfoils  "
          f"commit {git_hash()}\n")

    oofs, gains = [], []
    t0 = time.perf_counter()

    for fold in range(N_FOLDS):
        print(f"fold {fold}  ({time.perf_counter() - t0:.0f}s elapsed)")
        oof, gain = run_fold(df, fold)
        oofs.append(oof)
        gains.append(gain)

    oof = pd.concat(oofs, ignore_index=True)
    gain = pd.concat(gains, ignore_index=True)

    # Every row predicted exactly once. If this fails, a fold was skipped or
    # an airfoil landed in two folds -- either way the CV is not what it says.
    assert len(oof) == len(df), f"{len(oof)} oof rows vs {len(df)} dataset rows"
    assert oof.groupby(["airfoil", "re", "alpha"]).size().max() == 1, \
        "a row was predicted more than once"

    RESULTS.mkdir(exist_ok=True)
    oof.to_parquet(RESULTS / "m3_oof_v1.parquet", index=False)
    gain.to_csv(RESULTS / "m3_gain_v1.csv", index=False)

    print(f"\n{time.perf_counter() - t0:.0f}s total")
    print(f"wrote results/m3_oof_v1.parquet  ({len(oof):,} rows)")
    print("\nout-of-fold MAE, all rows:")
    for target in TARGETS:
        err = np.abs(oof[f"{target}_pred"] - oof[target])
        floor_err = np.abs(oof[f"{target}_floor"] - oof[target])
        print(f"  {target:<10} gbm {err.mean():.5f}   floor {floor_err.mean():.5f}"
              f"   ratio {floor_err.mean() / err.mean():.2f}")

    print("\nper-fold cl MAE (spread tells you how noisy the estimate is):")
    per_fold = (oof.assign(e=np.abs(oof["cl_pred"] - oof["cl"]))
                   .groupby("fold")["e"].mean())
    print(per_fold.to_string())


if __name__ == "__main__":
    main()