"""
GBM vs MLP on identical rows, in a form one airfoil cannot hide in.

Session D, part 2, M3 week 2. The five-fold MLP headline reported cd MAE of
4.85e7 in original units: b707b (a CST fit with surface weights of +-36) sat in
fold 2's TEST set, the network extrapolated to cl ~ +-6 and log10_cd ~ 13, and
10**13 averaged into everything. Fold 2's validation curves were the cleanest of
the five -- validation can only warn about extremes it contains.

The mean over all rows is still the primary number and is reported as-is: the
blow-up IS the v0 result. Beside it, for both models on the same rows:

  mae_unflagged  MAE with the census set removed. The rule is GEOMETRY ONLY --
                 max |surface weight| > 2, from Tuesday's census -- blind to
                 either model's errors, and applied to both models identically.
                 A sensitivity analysis, never a replacement for mae_all.
  median, p99    robust to any single airfoil
  max            the worst row, which is what a design loop will find

Then per-fold paired cl differences (MLP - GBM, bar 0.003), with and without the
flagged set, and both models side by side on each flagged airfoil, including the
largest cd each predicts anywhere on its polars.

    uv run scripts/paired_check.py            # rule: max |w| > 2
    uv run scripts/paired_check.py 5          # stricter

Reads results/m3_oof_<v>.parquet (GBM) and results/m3_oof_mlp_<v>.parquet, both
of the same data version (versions.py).
Prints only; Friday's compare_models.py writes the report.
"""

from __future__ import annotations

import sys

import pandas as pd

from train_gbm import DATASET
from versions import versioned

KEY = ["airfoil", "re", "alpha"]
W = [f"u{i}" for i in range(8)] + [f"l{i}" for i in range(8)]

def main() -> None:
    limit = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
    pd.set_option("display.width", 200)
    fmt = lambda x: f"{x:.4g}"                                       # noqa: E731

    g = pd.read_parquet(versioned("m3_oof", "parquet"))
    m = pd.read_parquet(versioned("m3_oof_mlp", "parquet"))
    d = g.merge(m[KEY + [c for c in m.columns if c.endswith("_pred")]],
                on=KEY, suffixes=("_gbm", "_mlp"), validate="one_to_one")
    assert len(d) == len(g) == len(m), "rows lost in the join"

    # The census rule: geometry only, blind to both models' errors.
    geo = (pd.read_parquet(DATASET, columns=["airfoil"] + W)
           .drop_duplicates("airfoil").set_index("airfoil"))
    flagged = set(geo.index[geo[W].abs().max(axis=1) > limit])
    d["flagged"] = d["airfoil"].isin(flagged)
    print(f"census rule max|w| > {limit:g}: {len(flagged)} airfoils, "
          f"{d['flagged'].sum():,} rows: {sorted(flagged)}\n")

    err = {mdl: {
        "cl": (d[f"cl_pred_{mdl}"] - d["cl"]).abs(),
        "cd": (10 ** d[f"log10_cd_pred_{mdl}"] - 10 ** d["log10_cd"]).abs(),
        "cm": (d[f"cm_pred_{mdl}"] - d["cm"]).abs(),
        "log10_cd": (d[f"log10_cd_pred_{mdl}"] - d["log10_cd"]).abs(),
    } for mdl in ("gbm", "mlp")}

    rows = []
    for t in ("cl", "cd", "cm", "log10_cd"):
        for mdl in ("gbm", "mlp"):
            e = err[mdl][t]
            rows.append({"target": t, "model": mdl,
                         "mae_all": e.mean(), "mae_unflagged": e[~d["flagged"]].mean(),
                         "median": e.median(), "p99": e.quantile(0.99), "max": e.max()})
    tab = pd.DataFrame(rows).set_index(["target", "model"])
    print("mae_all is the result; the rest are companions (cd in original units)")
    print(tab.to_string(float_format=fmt), "\n")

    f = d.assign(eg=err["gbm"]["cl"], em=err["mlp"]["cl"])
    diff = lambda x: x["em"].mean() - x["eg"].mean()                  # noqa: E731
    pf = pd.DataFrame({
        "all": f.groupby("fold").apply(diff, include_groups=False),
        "unflagged": f[~f["flagged"]].groupby("fold").apply(diff, include_groups=False),
    })
    print("cl, per-fold paired difference MLP - GBM  (negative = MLP better; bar 0.003)")
    print(pf.to_string(float_format=lambda x: f"{x:+.4f}"), "\n")

    if flagged:
        fl = d[d["flagged"]]
        fa = f[f["flagged"]].groupby("airfoil").agg(
            fold=("fold", "first"), gbm_cl=("eg", "mean"), mlp_cl=("em", "mean"))
        for col, src in (("true_max_cd", "log10_cd"), ("gbm_max_cd", "log10_cd_pred_gbm"),
                         ("mlp_max_cd", "log10_cd_pred_mlp")):
            fa[col] = 10 ** fl.groupby("airfoil")[src].max()
        fa["max_abs_w"] = geo.loc[fa.index, W].abs().max(axis=1)
        print("the flagged airfoils, both models  (max cd = largest cd predicted "
              "anywhere on its polars)")
        print(fa.sort_values("mlp_cl", ascending=False).to_string(float_format=fmt))

if __name__ == "__main__":
    main()
