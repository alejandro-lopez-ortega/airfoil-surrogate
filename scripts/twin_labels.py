"""Does XFOIL agree with itself? Same-section pairs, label against label.

M6 week 1, after block 5. Some airfoils whose twin (< 0.002 chord, the page's
distance) was in the training set still have large out-of-fold errors: the
fx77w258 / fx77w270 and sc1094r8 / sc1095r8 pairs above 0.1 in cl. Either the
network fails on both, or XFOIL gives two polars for one shape -- and a network
trained on one copy then predicts the other copy's polar with exactly that
disagreement. This compares the labels directly, nothing trained:

    uv run scripts/twin_labels.py

For every pair of airfoils in the dataset within 0.002 chord of each other
(either fold), it takes the (re, alpha) points both converged at and reports the
mean |difference| of cl, log10_cd and cm between the two XFOIL polars, beside
each airfoil's out-of-fold cl error from the served networks. Seconds, no GPU.
Writes results/m6_twin_labels_<v>.md.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from airfoil_surrogate import corpus
from airfoil_surrogate.features import CST_COLS
from train_gbm import DATASET, TARGETS, git_hash
from versions import versioned

OOF = versioned("m3_oof_mlp_tuned", "parquet")
HEADLINE_CL = 0.0337          # the served networks' out-of-fold cl MAE


def main() -> None:
    if not DATASET.exists() or not OOF.exists():
        sys.exit(f"STOP: {DATASET} or {OOF} not found. Run from the repo root.")
    df = pd.read_parquet(DATASET)
    df["airfoil"] = df["airfoil"].astype(str)
    # what the distance leaves out, beside each pair: trailing-edge thickness (a network input, but
    # not in the distance) and how far the raw file is from its CST fit (which no input carries)
    extra = [c for c in ("fit_max_dy",) if c in df.columns]
    af = df.groupby("airfoil", sort=True)[CST_COLS + ["fold"] + extra].first()
    names, fold = af.index.to_numpy(), af["fold"].to_numpy()

    d = cdist(*(2 * [corpus.surfaces(af[CST_COLS].to_numpy(np.float64), te=False)]), metric="chebyshev")
    i, j = np.nonzero(np.triu(d < corpus.SAME_SECTION, k=1))
    print(f"{len(af)} airfoils; {len(i)} pairs within {corpus.SAME_SECTION} chord "
          f"({int((fold[i] != fold[j]).sum())} of them in different folds)\n")

    oof = pd.read_parquet(OOF, columns=["airfoil", "cl", "cl_pred"])
    oof["airfoil"] = oof["airfoil"].astype(str)
    cl_err = (oof["cl_pred"] - oof["cl"]).abs().groupby(oof["airfoil"]).mean()

    lab = df.set_index(["airfoil", "re", "alpha"])[TARGETS]
    rows = []
    for a, b, dist, same in zip(names[i], names[j], d[i, j], fold[i] == fold[j], strict=True):
        both = lab.loc[a].join(lab.loc[b], lsuffix="_a", rsuffix="_b", how="inner")
        r = {"a": a, "b": b, "distance": dist, "same fold": bool(same), "shared points": len(both)}
        for t in TARGETS:
            diff = (both[f"{t}_a"] - both[f"{t}_b"]).abs()
            r[f"|Δ{t}| labels"] = float(diff.mean()) if len(both) else np.nan
        r["cl error a"], r["cl error b"] = cl_err[a], cl_err[b]
        r["te a"], r["te b"] = af.at[a, "te_thickness"], af.at[b, "te_thickness"]
        for c in extra:
            r[f"{c} a"], r[f"{c} b"] = af.at[a, c], af.at[b, c]
        rows.append(r)
    pairs = pd.DataFrame(rows).sort_values("|Δcl| labels", ascending=False)

    q = pairs["|Δcl| labels"].quantile([0.5, 0.9])
    over = int((pairs["|Δcl| labels"] > HEADLINE_CL).sum())
    cross = pairs[~pairs["same fold"]]
    dte = (pairs["te a"] - pairs["te b"]).abs()
    big = pairs["|Δcl| labels"] > HEADLINE_CL
    te_line = (f"\nTrailing-edge thickness difference, median: {dte[big].median():.5f} chord for the "
               f"{int(big.sum())} pairs above, {dte[~big].median():.5f} for the rest.")
    rho = np.nan
    if len(cross) > 2:
        e = cross[["cl error a", "cl error b"]].mean(axis=1)
        rho = cross["|Δcl| labels"].corr(e, method="spearman")
    summary = (f"label |Δcl| between the two copies: median {q[0.5]:.4f}, 90 % {q[0.9]:.4f}; "
               f"{over} of {len(pairs)} pairs disagree by more than the served networks' cl MAE "
               f"({HEADLINE_CL}).\nPairs in different folds: rank correlation between the label "
               f"disagreement and the two airfoils' mean out-of-fold cl error: {rho:.2f}." + te_line)
    print(pairs.head(20).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n{summary}")

    out = versioned("m6_twin_labels", "md")
    pairs.insert(0, "rank", range(1, len(pairs) + 1))
    out.write_text(
        f"# Same-section pairs: does XFOIL agree with itself?\n\n- commit `{git_hash()}`\n"
        f"- data `{DATASET}`; errors from `{OOF}`\n- pairs within {corpus.SAME_SECTION} chord, the page's "
        f"distance (LE term included, TE thickness excluded); labels compared at the (re, alpha) points "
        f"both converged at\n\n{summary}\n\n"
        f"{pairs.drop(columns='rank').to_markdown(index=False, floatfmt='.4g')}\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
