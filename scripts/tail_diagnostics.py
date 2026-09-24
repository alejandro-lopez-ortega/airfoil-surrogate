"""
Is the MLP excellent on typical rows and catastrophic on a few?

Session C follow-up, M3 week 2. Called from train_mlp.run_fold after the
restore, so every number here is the best epoch's model.

WHY
---
v0 on fold 0 beat the GBM by 36% on cl MAE, yet its validation MSE jumped 2-3x
between consecutive epochs and sat ABOVE 1 at epochs 1-3 -- worse than
predicting the training mean. Both fit one hypothesis: a few rows with enormous
errors dominating a squared loss, on geometries outside the training
distribution, where SiLU extrapolates without bound and trees cannot (a GBM's
prediction never leaves the range of its leaf values).

At M5 this matters beyond the MAE. A surrogate sits inside a design loop, and
optimisers are very good at finding where a surrogate is wrong.

WHAT IT MEASURES -- none of it assumes the hypothesis
-----------------------------------------------------
  1. Tails on test, per model and target: MAE, RMSE, RMSE/MAE, p99, max, and the
     share of squared error carried by the worst 1% of rows. For reference,
     normal errors give RMSE/MAE ~1.25 and a top-1% share of ~0.1; heavy tails
     push both up.
  2. Distance from the training distribution: per test airfoil, the largest |z|
     over its 18 CST features, standardised by TRAIN. cl MAE by that distance,
     both models. Extrapolation predicts the MLP/GBM ratio RISES with distance.
     With 18 features, typical airfoils land around max|z| ~ 2 by chance alone.
  3. Who drives validation: each val airfoil's share of val squared error at
     the restored epoch, beside its distance. If a handful carry most of it,
     the epoch-to-epoch noise has its explanation.

Takes val predictions already computed (z-units) rather than the model, so this
module imports nothing from train_mlp and there is no import cycle.

Writes results/m3_mlp_tails_<tag>_<v>.md, and the test predictions to
results/m3_mlp_preds_<tag>_<v>.parquet -- a SCRATCH file, do not commit it.
Thursday's five-fold harness run writes the OOF that gets tracked.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from train_gbm import CST_COLS, FEATURES, RESULTS, TARGETS, git_hash
from versions import versioned

Z_BINS = [0, 2, 3, 4, 6, np.inf]


def _abs_errors(preds: dict[str, np.ndarray], test: pd.DataFrame) -> dict[str, np.ndarray]:
    """|error| in the units anyone using the surrogate cares about."""
    return {
        "cl": np.abs(preds["cl"] - test["cl"].to_numpy()),
        "cd": np.abs(10 ** preds["log10_cd"] - 10 ** test["log10_cd"].to_numpy()),
        "cm": np.abs(preds["cm"] - test["cm"].to_numpy()),
    }


def _max_abs_z(df: pd.DataFrame, sc) -> pd.Series:
    """Per airfoil: the largest |z| over the 18 CST features, train-standardised.

    CST features are constant within an airfoil, so max over its rows is just
    its value; the groupby is for the index.
    """
    idx = [FEATURES.index(c) for c in CST_COLS]
    z = np.abs(sc.transform_features(df)[:, idx]).max(axis=1)
    return pd.Series(z, index=df.index).groupby(df["airfoil"]).max()


def _rank_corr(a: pd.Series, b: pd.Series) -> float:
    """Spearman without scipy: Pearson on ranks."""
    return float(a.rank().corr(b.rank()))


def tail_diagnostics(test: pd.DataFrame, val: pd.DataFrame, sc,
                     val_pred_z: np.ndarray,
                     mlp: dict[str, np.ndarray], gbm: dict[str, np.ndarray],
                     tag: str) -> None:
    fmt = lambda x: f"{x:.4g}"                                   # noqa: E731
    md = [f"# M3 Session C: MLP tails, {tag}\n", f"- commit: `{git_hash()}`\n"]
    E = {"gbm": _abs_errors(gbm, test), "mlp": _abs_errors(mlp, test)}

    # ---- 1. tails on test ---------------------------------------------------
    rows = []
    for t in ("cl", "cd", "cm"):
        for m in ("gbm", "mlp"):
            e = E[m][t]
            se = np.sort(e ** 2)[::-1]
            k = max(1, len(e) // 100)
            rows.append({"target": t, "model": m,
                         "mae": e.mean(), "rmse": np.sqrt((e ** 2).mean()),
                         "p99": np.quantile(e, 0.99), "max": e.max(),
                         "top1%_share": se[:k].sum() / se.sum()})
    tails = pd.DataFrame(rows).set_index(["target", "model"])
    tails.insert(2, "rmse/mae", tails["rmse"] / tails["mae"])
    print("=" * 72 + "\nTAILS, test rows  (normal errors: rmse/mae ~1.25, "
          "top1%_share ~0.1)\n" + "=" * 72)
    print(tails.to_string(float_format=fmt))
    md += ["## 1. Tails on test\n",
           "Normal errors would give rmse/mae ~1.25 and top1%_share ~0.1.\n",
           tails.to_markdown(floatfmt=".4g"), ""]

    # ---- 2. error vs distance from the training distribution ----------------
    per_af = pd.DataFrame({
        "gbm": pd.Series(E["gbm"]["cl"], index=test.index).groupby(test["airfoil"]).mean(),
        "mlp": pd.Series(E["mlp"]["cl"], index=test.index).groupby(test["airfoil"]).mean(),
        "max_abs_z": _max_abs_z(test, sc),
    })
    per_af["mlp/gbm"] = per_af["mlp"] / per_af["gbm"]
    by_z = per_af.groupby(pd.cut(per_af["max_abs_z"], Z_BINS), observed=True).agg(
        airfoils=("mlp", "size"), gbm=("gbm", "mean"), mlp=("mlp", "mean"))
    by_z["mlp/gbm"] = by_z["mlp"] / by_z["gbm"]
    rc = {m: _rank_corr(per_af[m], per_af["max_abs_z"]) for m in ("gbm", "mlp", "mlp/gbm")}

    print("\n" + "=" * 72 + "\ncl MAE BY DISTANCE FROM TRAIN  (max |z| over the 18 CST "
          "features, per test airfoil)\n" + "=" * 72)
    print(by_z.to_string(float_format=fmt))
    print(f"\nrank corr with max|z|:  gbm {rc['gbm']:+.2f}   mlp {rc['mlp']:+.2f}   "
          f"mlp/gbm {rc['mlp/gbm']:+.2f}   <- extrapolation predicts the last is positive")
    worst = per_af.nlargest(10, "mlp")
    print(f"\n10 worst test airfoils for the MLP, cl MAE\n{worst.to_string(float_format=fmt)}")
    md += ["## 2. cl MAE by distance from the training distribution\n",
           "max |z| over the 18 CST features, standardised by train, per test airfoil.\n",
           by_z.to_markdown(floatfmt=".4g"), "",
           f"Rank correlation with max|z|: gbm {rc['gbm']:+.2f}, mlp {rc['mlp']:+.2f}, "
           f"mlp/gbm {rc['mlp/gbm']:+.2f}.\n",
           "### 10 worst test airfoils for the MLP\n", worst.to_markdown(floatfmt=".4g"), ""]

    # ---- 3. who drives the validation loss ----------------------------------
    se_v = ((val_pred_z - sc.transform_targets(val)) ** 2).sum(axis=1)
    share = pd.Series(se_v, index=val.index).groupby(val["airfoil"]).sum() / se_v.sum()
    vdf = (pd.DataFrame({"share": share, "max_abs_z": _max_abs_z(val, sc)})
           .sort_values("share", ascending=False))
    n_af = len(vdf)
    top5 = float(vdf["share"].head(5).sum())
    rc_v = _rank_corr(vdf["share"], vdf["max_abs_z"])
    print("\n" + "=" * 72 + "\nWHO DRIVES VALIDATION  (share of val squared error, "
          "restored epoch)\n" + "=" * 72)
    print(f"{n_af} val airfoils. The top 5 carry {top5:.0%} of squared error; "
          f"an even spread would give {5 / n_af:.1%}.")
    print(f"rank corr of share with max|z|: {rc_v:+.2f}\n")
    print(vdf.head(10).to_string(float_format=fmt))
    md += ["## 3. Who drives the validation loss\n",
           f"{n_af} val airfoils; top 5 carry {top5:.0%} of squared error "
           f"(even spread: {5 / n_af:.1%}). Rank corr of share with max|z|: {rc_v:+.2f}.\n",
           vdf.head(10).to_markdown(floatfmt=".4g"), ""]

    # ---- write ---------------------------------------------------------------
    RESULTS.mkdir(exist_ok=True)
    report = versioned(f"m3_mlp_tails_{tag}", "md")
    report.write_text("\n".join(md))

    keep = [c for c in ["airfoil", "re", "alpha", "fold", "cl_zigzag", "post_stall"]
            if c in test.columns]
    preds = test[keep + TARGETS].copy()
    for t in TARGETS:
        preds[f"{t}_mlp"] = mlp[t]
        preds[f"{t}_gbm"] = gbm[t]
    scratch = versioned(f"m3_mlp_preds_{tag}", "parquet")
    preds.to_parquet(scratch, index=False)
    print(f"\nwrote {report}\nwrote {scratch}   <- scratch, do not commit")