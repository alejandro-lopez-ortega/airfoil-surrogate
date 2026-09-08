"""Where does XFOIL stop telling the truth at high alpha?

Session K found fx79w660a "converging" at all 41 alphas while producing a CL
curve that rises, falls, and rises again. Convergence is not validity. The M2
question is what to do about it, and there are three candidate answers:

  (a) a global alpha ceiling  -- simple, but stall alpha varies enormously by
      section, so it throws away good data for thin airfoils and keeps bad
      data for thick ones
  (b) a per-airfoil post-stall FLAG -- keeps everything, lets the model (or a
      later filter) decide
  (c) truncate each airfoil at its own CL peak

This script produces the evidence to choose between them. It runs on data you
already have -- no XFOIL.

Usage:
    uv run scripts/alpha_ceiling.py --csv data/processed/batch_derisk.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def analyse_airfoil(d: pd.DataFrame) -> dict:
    """One airfoil's converged polar, sorted by alpha. Returns diagnostics."""
    d = d[d.converged].sort_values("alpha")
    if len(d) < 5:
        return {}

    a = d.alpha.to_numpy()
    cl = d.cl.to_numpy()
    cd = d.cd.to_numpy()

    i_peak = int(np.argmax(cl))
    a_peak = float(a[i_peak])
    cl_peak = float(cl[i_peak])

    # Linear-range slope, for reference. Thin-airfoil theory says 0.110/deg.
    lin = (a >= -2) & (a <= 4)
    slope = float(np.polyfit(a[lin], cl[lin], 1)[0]) if lin.sum() > 2 else np.nan

    # RECOVERY: CL falls and then rises again by a non-trivial amount. A real
    # polar does not do this. Post-stall CL can be flat or noisy, but a clean
    # dip-and-recover is the signature fx79w660a showed.
    recovery = 0.0
    running_min = cl[0]
    seen_drop = False
    for v in cl:
        if v < running_min:
            running_min = v
            seen_drop = True
        elif seen_drop:
            recovery = max(recovery, v - running_min)

    # Does CL peak in the interior, i.e. did we capture a stall at all?
    stalled = i_peak < len(a) - 1

    # CD monotonicity above zero lift. Drag should not fall as incidence rises.
    up = a >= 0
    cd_up = cd[up]
    cd_drops = int(np.sum(np.diff(cd_up) < -1e-5)) if cd_up.size > 2 else 0

    return {
        "n_conv": len(d),
        "a_peak": a_peak,
        "cl_peak": cl_peak,
        "slope": slope,
        "stalled": stalled,
        "recovery": recovery,
        "cd_drops": cd_drops,
        "a_max_conv": float(a.max()),
        "rows_above_peak": int((a > a_peak).sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path,
                    default=Path("data/processed/batch_derisk.csv"))
    ap.add_argument("--recovery-tol", type=float, default=0.02,
                    help="CL rise after a fall that counts as non-physical")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    print(f"{len(df)} rows, {df.airfoil.nunique()} airfoils, "
          f"{df.converged.sum()} converged\n")

    recs = {}
    for name, d in df.groupby("airfoil"):
        r = analyse_airfoil(d)
        if r:
            recs[name] = r
    s = pd.DataFrame(recs).T
    print(f"{len(s)} airfoils with >=5 converged points\n")

    # ---- 1. convergence vs alpha ----------------------------------------
    print("--- convergence rate by alpha (top of range) ---")
    byA = df.groupby("alpha").converged.mean() * 100
    print(byA[byA.index >= 8].round(1).to_string())

    # ---- 2. where does CL peak? -----------------------------------------
    print("\n--- alpha at CL peak, over airfoils that stall in range ---")
    st = s[s.stalled.astype(bool)]
    print(f"{len(st)}/{len(s)} airfoils peak BEFORE their last converged alpha")
    if len(st):
        q = st.a_peak.astype(float).describe(
            percentiles=[.05, .25, .5, .75, .95])
        print(q.round(2).to_string())

    # ---- 3. the non-physical ones ---------------------------------------
    print(f"\n--- CL recovery > {args.recovery_tol} (dip then rise) ---")
    bad = s[s.recovery.astype(float) > args.recovery_tol].copy()
    bad = bad.sort_values("recovery", ascending=False)
    print(f"{len(bad)}/{len(s)} airfoils = {100*len(bad)/len(s):.1f}%")
    if len(bad):
        print(bad[["a_peak", "cl_peak", "recovery", "n_conv"]]
              .head(12).round(3).to_string())

    # ---- 4. CD falling with incidence ------------------------------------
    print("\n--- CD decreasing above alpha=0 (should not happen) ---")
    cdb = s[s.cd_drops.astype(int) > 0]
    print(f"{len(cdb)}/{len(s)} airfoils = {100*len(cdb)/len(s):.1f}%")

    # ---- 5. what would a global ceiling cost? ----------------------------
    print("\n--- cost of a GLOBAL alpha ceiling ---")
    conv = df[df.converged]
    for cap in (8.0, 10.0, 12.0, 13.0, 14.0, 15.0):
        kept = (conv.alpha <= cap).sum()
        # how many airfoils would lose their stall peak entirely?
        lost = (st.a_peak.astype(float) > cap).sum()
        print(f"  cap {cap:5.1f}: keeps {kept:5d}/{len(conv)} rows "
              f"({100*kept/len(conv):5.1f}%), "
              f"discards the CL peak of {lost:3d} airfoils")

    # ---- 6. would a per-airfoil flag be cleaner? -------------------------
    print("\n--- cost of a PER-AIRFOIL post-stall flag ---")
    n_post = int(s.rows_above_peak.astype(int).sum())
    print(f"  flags {n_post} rows ({100*n_post/len(conv):.1f}% of converged) "
          f"as post-stall, keeps everything")
    print("  and the flag is cheap: alpha > argmax(CL) per (airfoil, Re)")

    print("\nSanity: linear-range slope across all airfoils "
          f"median {s.slope.astype(float).median():.4f}/deg "
          "(thin-airfoil theory 0.110)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())