"""
Five folds, out-of-fold predictions for every row -- for any model.

Session A, M3 week 2. The protocol moved to cv_harness.py; this file is the
command line and the adapters that turn each model into the one signature the
harness accepts:

    fit_predict(train, val, test) -> ({target: preds}, diag_frame_or_None)

    uv run scripts/run_cv.py                      # gbm, exactly as week 1
    uv run scripts/run_cv.py --model linear       # Session F, once written
    uv run scripts/run_cv.py --model gbm --folds 0 --out /tmp/f0.parquet

Output names. The GBM keeps week 1's -- analyze_cv.py, compare_neuralfoil.py
and results/m3_week1_summary.md all point at them:

    gbm      results/m3_oof_<v>.parquet          results/m3_gain_<v>.csv
    <model>  results/m3_oof_<model>_<v>.parquet  results/m3_diag_<model>_<v>.csv

<v> is DATA_VERSION from versions.py; with v1 these are exactly week 1's names.

REFACTOR GATE (run once, Monday): the GBM through the new harness must
reproduce the committed OOF file exactly.

    uv run scripts/run_cv.py --model gbm --out /tmp/oof_refactor.parquet
    uv run python -c "import pandas as pd; pd.testing.assert_frame_equal(pd.read_parquet('results/m3_oof_v1.parquet'), pd.read_parquet('/tmp/oof_refactor.parquet')); print('identical')"
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import lightgbm as lgb
import numpy as np  # noqa: F401 -- fit_predict_linear needs it once written
import pandas as pd

# scripts/ is on sys.path when run this way.
from train_gbm import (
    DATASET, FEATURES, TARGETS, GBM_PARAMS, EARLY_STOPPING_ROUNDS,
    git_hash,
)
from versions import DATA_VERSION, versioned
from train_config import MODELS, PROTOCOL, model_config
from train_gbm import CST_COLS, compute_floor  # noqa: F401 -- for fit_predict_linear
from cv_harness import N_FOLDS, run_cv, summarize


# ----------------------------------------------------------------------------
# gbm -- week 1's loop body, moved, not changed
# ----------------------------------------------------------------------------
def fit_predict_gbm(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame,
                    params: dict = GBM_PARAMS,
                    early_stopping_rounds: int = EARLY_STOPPING_ROUNDS):
    """One LightGBM regressor per target, early-stopped on val."""
    preds, gain_rows = {}, []
    for target in TARGETS:
        model = lgb.LGBMRegressor(**params)
        model.fit(
            train[FEATURES], train[target],
            eval_X=val[FEATURES], eval_y=val[target],
            eval_metric="l2",
            callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
        )
        preds[target] = model.predict(test[FEATURES])

        gain = pd.Series(model.booster_.feature_importance("gain"), index=FEATURES)
        gain_rows.append(
            gain.rename("gain").to_frame()
            .assign(target=target, trees=model.best_iteration_)
            .rename_axis("feature").reset_index()
        )
        print(f"  {target:<10} {model.best_iteration_:>6} trees")

    return preds, pd.concat(gain_rows, ignore_index=True)


# ----------------------------------------------------------------------------
# linear -- YOURS (Session F; needs nothing but Monday's harness, so pull it
# forward if a weekday runs short)
# ----------------------------------------------------------------------------
def fit_predict_linear(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """The floor, plus a shift that is LINEAR in the 18 CST weights.

        pred(airfoil, re, alpha) = floor(re, alpha) + w . cst(airfoil) + b

    One weight vector per target, fitted by least squares on the training
    rows' residuals from the floor. No alpha or Re in the linear part: the
    floor already carries the average polar's whole shape, stall curvature and
    drag bucket included, which a term linear in alpha could not.

    Why this model and not plain regression on the 20 features. This one is
    thin-airfoil theory written as a baseline. The camber line is linear in
    the CST weights -- it is (upper + lower) / 2, and both are linear in their
    weights -- and thin-airfoil theory makes alpha_L0 and cm_ac linear
    functionals of the camber line. So to first order, a new airfoil's cl
    polar is the average polar shifted by a constant that is linear in its CST
    weights. That is exactly what this fits. For cd it has no such pedigree;
    "thicker means draggier, log-linearly" is all it can say.

    So the table reads as a ladder, each rung nesting the one below:

        floor            knows no geometry
        floor + linear   knows first-order geometry -- thin-airfoil theory
        gbm / mlp        whatever is left: thickness effects on the lift
                         slope, the bubble, stall, everything nonlinear

    If this lands near the GBM's 0.0615 on cl, the GBM has mostly learned
    thin-airfoil theory and "removes two thirds of the floor's error" is a
    less impressive sentence than it sounded. If it lands near the floor's
    0.195, geometry matters in a way linear cannot express. Write your guess
    in NOTES.md before running it.

    Steps:
      1. floor on the TRAINING rows: compute_floor(train, train). In-sample,
         which is fine -- it is a feature of the fit, not a score.
      2. floor on the test rows: compute_floor(train, test).
      3. design matrix: a column of ones, then train[CST_COLS]. np.column_stack.
      4. per target: w = np.linalg.lstsq(X_train, y_train - floor_train)[0],
         then pred = floor_test + X_test @ w.
      5. return (preds, None).

    Fit on `train` only and ignore `val`. There is no early stopping here, so
    val has no job -- but the GBM and the MLP never fit on those airfoils, and
    a baseline that quietly trains on 25% more geometry than the models it is
    a baseline FOR is not one.
    """
    floor_train = compute_floor(train, train)
    floor_test = compute_floor(train, test)
    X_train = np.column_stack([np.ones(len(train)), train[CST_COLS]])
    X_test = np.column_stack([np.ones(len(test)), test[CST_COLS]])
    preds = {}
    for target in TARGETS:
        y_train = train[target].to_numpy()
        w = np.linalg.lstsq(X_train, y_train - floor_train[target], rcond=None)[0]
        preds[target] = floor_test[target] + X_test @ w
    return preds, None

def make_fit_predict(name: str):
    """Turn [models.<name>] of configs/train.toml into the function the harness
    takes. A new experiment is a new table in that file, not new code here."""
    cfg = model_config(name)
    kind = cfg["kind"]
    if kind == "gbm":
        return partial(fit_predict_gbm,
                       params=dict(cfg["params"], random_state=PROTOCOL["seed"]),
                       early_stopping_rounds=cfg["early_stopping_rounds"])
    if kind == "linear":
        return fit_predict_linear
    if kind == "mlp":
        def fit_predict(train, val, test, save_to=None):
            # imported here so torch loads only when an MLP is asked for
            from train_mlp import fit_predict_mlp
            return fit_predict_mlp(train, val, test, seed=PROTOCOL["seed"],
                                   params=cfg["params"], clamp=cfg["clamp"], save_to=save_to)
        return fit_predict
    raise ValueError(f"[models.{name}]: kind {kind!r}; expected gbm, linear or mlp")


def default_paths(model: str, folds: list[int] | None) -> tuple[Path, Path]:
    partial = "" if folds is None else "_folds" + "".join(map(str, sorted(folds)))
    if model == "gbm" and not partial:
        return versioned("m3_oof", "parquet"), versioned("m3_gain", "csv")
    return (versioned(f"m3_oof_{model}{partial}", "parquet"),
            versioned(f"m3_diag_{model}{partial}", "csv"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), default="gbm")
    ap.add_argument("--folds", type=int, nargs="+", default=None,
                    help="subset of folds, for a smoke test; default all five")
    ap.add_argument("--out", type=Path, default=None,
                    help="OOF parquet; default depends on --model")
    ap.add_argument("--diag-out", type=Path, default=None)
    ap.add_argument("--save-models", action="store_true",
                    help="keep each fold's fitted model in models/<model>_<v>/ (MLPs only)")
    args = ap.parse_args()

    if args.folds is not None and sorted(args.folds) == list(range(N_FOLDS)):
        args.folds = None   # all five, by another name

    out, diag_out = default_paths(args.model, args.folds)
    if args.out is not None:
        out = args.out
        diag_out = args.diag_out or out.with_suffix(".diag.csv")
    elif args.diag_out is not None:
        diag_out = args.diag_out

    df = pd.read_parquet(DATASET)
    print(f"{args.model}   {len(df):,} rows  {df['airfoil'].nunique()} airfoils  "
          f"commit {git_hash()}\n")

    model_dir = None
    if args.save_models:
        if model_config(args.model)["kind"] != "mlp":
            ap.error("--save-models: only the MLPs know how to save themselves so far")
        model_dir = Path("models") / f"{args.model}_{DATA_VERSION}"

    oof, diag = run_cv(df, make_fit_predict(args.model), args.folds, model_dir)
    if model_dir is not None:
        print(f"saved {len(list(model_dir.glob('fold*.pt')))} model file(s) in {model_dir}/")

    out.parent.mkdir(parents=True, exist_ok=True)
    oof.to_parquet(out, index=False)
    print(f"wrote {out}  ({len(oof):,} rows)")
    if diag is not None:
        diag.to_csv(diag_out, index=False)
        print(f"wrote {diag_out}")

    summarize(oof, args.model)


if __name__ == "__main__":
    main()
