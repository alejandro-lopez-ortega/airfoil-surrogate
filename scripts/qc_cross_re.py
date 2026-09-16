"""
Cross-Re consistency: does cl at fixed alpha change plausibly with Reynolds?

Found in Session E. The two worst airfoils by cl MAE (s9104, s9104BTE) turned
out to have nonphysical XFOIL solutions rather than hard-to-predict ones --
s9104's cl at Re=1e7 starts at 1.85 and climbs to 2.8, against 0.5-0.8 at 1e6.
A jump of that size between adjacent Re is not physics: in the linear range Re
moves cl by a few percent, not by a factor of three.

M2's QC screens each sweep in isolation, so nothing catches this. cl_zigzag
flagged both airfoils, but cl_zigzag cannot tell real separation-bubble
oscillation (keep -- it is the physics the surrogate should learn) from solver
garbage (drop). This screen separates them.

MEASUREMENTS ONLY. Every airfoil gets a number; no threshold is applied here.
Recording a measurement only when it already exceeds a cut makes the column
circular -- the distribution's minimum becomes the cut. Same lesson as te_gap
in audit_uiuc.py.

    uv run scripts/qc_cross_re.py

Writes data/processed/qc_cross_re_v1.csv (per airfoil x Re pair) and prints
the distribution so the threshold can be chosen with the numbers in view.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

POLARS = Path("data/processed/m2_polars_v1.csv")
QC = Path("data/processed/qc_m2_polars_v1.csv")
OUT = Path("data/processed/qc_cross_re_v1.csv")

RE_LADDER = [1e5, 3e5, 1e6, 3e6, 1e7]
PAIRS = list(zip(RE_LADDER[:-1], RE_LADDER[1:]))

# Linear range only. Above stall, cl at fixed alpha legitimately differs a lot
# between Re -- that is real physics and would swamp the signal.
ALPHA_WINDOW = (-2.0, 4.0)
MIN_SHARED_ALPHA = 5   # need enough shared points for the median to mean anything


def main() -> None:
    polars = pd.read_csv(POLARS)
    conv = polars[polars["converged"]]
    conv = conv[conv["alpha"].between(*ALPHA_WINDOW)]

    assert not conv.duplicated(["airfoil", "re", "alpha"]).any(), "duplicate rows"

    # (airfoil, alpha) x re -> cl. NaN where that Re did not converge there.
    wide = conv.pivot(index=["airfoil", "alpha"], columns="re", values="cl")

    rows = []
    for lo, hi in PAIRS:
        if lo not in wide.columns or hi not in wide.columns:
            continue
        d = (wide[hi] - wide[lo]).abs().dropna()
        g = d.groupby(level="airfoil")
        rows.append(pd.DataFrame({
            "re_lo": lo, "re_hi": hi,
            "n_shared_alpha": g.size(),
            "median_dcl": g.median(),
            "max_dcl": g.max(),
        }).reset_index())

    pairs_df = pd.concat(rows, ignore_index=True)
    pairs_df = pairs_df[pairs_df["n_shared_alpha"] >= MIN_SHARED_ALPHA]

    # Per airfoil: the worst adjacent-Re pair. Median within a pair rather than
    # max, so one bad row does not condemn an airfoil -- max_dcl is kept
    # alongside for the case where a single spike is what you want to find.
    per_airfoil = (
        pairs_df.groupby("airfoil")
        .agg(worst_median_dcl=("median_dcl", "max"),
             worst_max_dcl=("max_dcl", "max"),
             n_pairs=("re_lo", "size"))
        .reset_index()
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pairs_df.to_csv(OUT, index=False)
    print(f"wrote {OUT}  ({len(pairs_df):,} airfoil x Re-pair rows, "
          f"{per_airfoil['airfoil'].nunique()} airfoils)\n")

    print("median |dcl| between adjacent Re, by pair:")
    print(pairs_df.groupby(["re_lo", "re_hi"])["median_dcl"]
          .quantile([0.5, 0.9, 0.99, 1.0]).unstack().to_string(), "\n")

    print("worst pair per airfoil, quantiles of median_dcl:")
    print(per_airfoil["worst_median_dcl"]
          .quantile([0.5, 0.9, 0.95, 0.99, 1.0]).to_string(), "\n")

    # Does this separate solver garbage from real oscillation? If the two
    # columns were measuring the same thing, this would be a tight diagonal.
    qc = pd.read_csv(QC)
    zig = qc.groupby("airfoil")["cl_zigzag"].max().rename("max_cl_zigzag")
    joined = per_airfoil.set_index("airfoil").join(zig)
    print("correlation with max cl_zigzag: "
          f"{joined['worst_median_dcl'].corr(joined['max_cl_zigzag']):.3f}\n")

    print("20 worst by cross-Re jump:")
    print(joined.nlargest(20, "worst_median_dcl")
          [["worst_median_dcl", "worst_max_dcl", "max_cl_zigzag"]].to_string(), "\n")

    # The two that started this.
    for name in ("s9104.dat", "s9104BTE.dat", "fx62k153.dat", "n0012.dat"):
        if name in joined.index:
            r = joined.loc[name]
            rank = (joined["worst_median_dcl"] > r["worst_median_dcl"]).sum() + 1
            print(f"{name:<16} median_dcl {r['worst_median_dcl']:.3f}  "
                  f"max {r['worst_max_dcl']:.3f}  "
                  f"zigzag {r['max_cl_zigzag']:.3f}  rank {rank}")


if __name__ == "__main__":
    main()