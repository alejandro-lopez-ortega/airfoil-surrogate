"""
NeuralFoil vs the GBM, against XFOIL truth, on identical rows.

Session F part 2. Reads results/neuralfoil_v1.parquet (an input, per airfoil,
reused by every data version) and results/m3_oof_<v>.parquet.

Order matters: anomalies first. nf_cd tops out at 7.89 and nf_confidence
bottoms at 5.6e-308, and if those rows are in the comparison they will dominate
any RMSE without appearing in a median.

    uv run scripts/compare_neuralfoil.py

Writes results/m3_neuralfoil_ref_<v>.md.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd

from versions import RESULTS, versioned

NF = RESULTS / "neuralfoil_v1.parquet"        # input: not versioned with the dataset
OOF = versioned("m3_oof", "parquet")
POLARS = Path("data/processed/m2_polars_v1.csv")

ZIGZAG_THRESHOLD = 0.148


def git_hash() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main() -> None:
    nf = pd.read_parquet(NF)
    oof = pd.read_parquet(OOF)
    lines = [f"# NeuralFoil reference vs GBM\n",
             f"- commit: `{git_hash()}`",
             f"- NeuralFoil: n_crit=9, model_size=large, same CST-18 params\n"]

    # ------------------------------------------------------------------
    # 1. Anomalies. Before anything else.
    # ------------------------------------------------------------------
    print("=" * 70)
    print("ANOMALIES")
    print("=" * 70)

    bad_cd = nf[nf["nf_cd"] > 0.5]
    print(f"\nnf_cd > 0.5 (a flat plate normal to flow is ~2): {len(bad_cd):,} rows"
          f"  {len(bad_cd)/len(nf):.3%}")
    if len(bad_cd):
        print(bad_cd.groupby("re").size().to_string())
        print(f"\nalpha range: {bad_cd['alpha'].min()} to {bad_cd['alpha'].max()}")
        print(f"confidence: median {bad_cd['nf_confidence'].median():.4f}")
        print(f"\ntop 10 by nf_cd:")
        print(bad_cd.nlargest(10, "nf_cd")
              [["airfoil", "re", "alpha", "nf_cl", "nf_cd", "nf_confidence"]]
              .to_string(index=False))

    denormal = nf[nf["nf_confidence"] < 1e-6]
    print(f"\nnf_confidence < 1e-6: {len(denormal):,} rows")
    if len(denormal):
        print(denormal.groupby("re").size().to_string())
        print(f"airfoils: {denormal['airfoil'].nunique()}")
        print(denormal.nsmallest(5, "nf_confidence")
              [["airfoil", "re", "alpha", "nf_cl", "nf_cd", "nf_confidence"]]
              .to_string(index=False))

    overlap = len(bad_cd.merge(denormal, on=["airfoil", "re", "alpha"]))
    print(f"\nrows in BOTH sets: {overlap:,}"
          f"  -- if this is high, low confidence is self-reporting the garbage")

    lines += ["## Anomalies\n",
              f"- `nf_cd > 0.5`: {len(bad_cd):,} rows ({len(bad_cd)/len(nf):.3%})",
              f"- `nf_confidence < 1e-6`: {len(denormal):,} rows",
              f"- in both: {overlap:,}\n"]

    # ------------------------------------------------------------------
    # 2. Comparison, on the GBM's own rows.
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("GBM vs NEURALFOIL, same rows, same XFOIL truth")
    print("=" * 70)

    d = oof.merge(nf, on=["airfoil", "re", "alpha"], how="inner")
    assert len(d) == len(oof), f"join lost rows: {len(oof)} -> {len(d)}"

    d["cd"] = 10 ** d["log10_cd"]
    d["cd_gbm"] = 10 ** d["log10_cd_pred"]

    d["e_cl_gbm"] = (d["cl_pred"] - d["cl"]).abs()
    d["e_cl_nf"] = (d["nf_cl"] - d["cl"]).abs()
    d["e_cm_gbm"] = (d["cm_pred"] - d["cm"]).abs()
    d["e_cm_nf"] = (d["nf_cm"] - d["cm"]).abs()
    d["e_cd_gbm"] = (d["cd_gbm"] - d["cd"]).abs()
    d["e_cd_nf"] = (d["nf_cd"] - d["cd"]).abs()

    head = pd.DataFrame({
        "gbm_mae": [d["e_cl_gbm"].mean(), d["e_cd_gbm"].mean(), d["e_cm_gbm"].mean()],
        "nf_mae": [d["e_cl_nf"].mean(), d["e_cd_nf"].mean(), d["e_cm_nf"].mean()],
    }, index=["cl", "cd", "cm"])
    head["nf_better_by"] = head["gbm_mae"] / head["nf_mae"]

    # Medians too: the means are exposed to the nf_cd tail found above.
    head["gbm_median"] = [d["e_cl_gbm"].median(), d["e_cd_gbm"].median(), d["e_cm_gbm"].median()]
    head["nf_median"] = [d["e_cl_nf"].median(), d["e_cd_nf"].median(), d["e_cm_nf"].median()]

    print(f"\n{len(d):,} rows\n")
    print(head.to_string())
    lines += ["## Headline\n", head.to_markdown(), ""]

    for by, label in [("re", "by Re"), (None, "by cl_zigzag quintile")]:
        if by is None:
            d["_bin"] = pd.qcut(d["cl_zigzag"], 5)
            by = "_bin"
        t = d.groupby(by, observed=True).agg(
            gbm_cl=("e_cl_gbm", "mean"), nf_cl=("e_cl_nf", "mean"),
            gbm_cd=("e_cd_gbm", "mean"), nf_cd=("e_cd_nf", "mean"),
            n=("cl", "size"))
        t["cl_ratio"] = t["gbm_cl"] / t["nf_cl"]
        print(f"\n{label}\n{t.to_string()}")
        lines += [f"### {label}\n", t.to_markdown(), ""]

    # Where does the GBM win? That is the only interesting cell.
    wins = d.groupby("re").apply(
        lambda g: (g["e_cl_gbm"] < g["e_cl_nf"]).mean(), include_groups=False)
    print(f"\nfraction of rows where GBM cl beats NeuralFoil, by Re:\n{wins.to_string()}")
    lines += ["### GBM win rate on cl, by Re\n", wins.to_frame("gbm_wins").to_markdown(), ""]

    # ------------------------------------------------------------------
    # 3. analysis_confidence vs our converged flag. Free external check.
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("CONFIDENCE vs CONVERGED  (all 333,740 requested rows)")
    print("=" * 70)

    polars = pd.read_csv(POLARS, usecols=["airfoil", "re", "alpha", "converged"])
    c = nf.merge(polars, on=["airfoil", "re", "alpha"], how="inner")
    print(f"\n{len(c):,} rows joined")
    print(c.groupby("converged")["nf_confidence"].describe()[
        ["count", "mean", "50%", "min"]].to_string())

    for thr in (0.5, 0.8, 0.9):
        pred = c["nf_confidence"] > thr
        agree = (pred == c["converged"]).mean()
        print(f"\nthreshold {thr}: agreement {agree:.3f}   "
              f"NF-confident but XFOIL failed {((pred) & ~c['converged']).sum():,}   "
              f"NF-unsure but XFOIL converged {((~pred) & c['converged']).sum():,}")

    lines += ["## analysis_confidence vs converged\n",
              c.groupby("converged")["nf_confidence"].describe().to_markdown(), ""]

    report = versioned("m3_neuralfoil_ref", "md")
    report.write_text("\n".join(lines))
    print(f"\nwrote {report}")


if __name__ == "__main__":
    main()