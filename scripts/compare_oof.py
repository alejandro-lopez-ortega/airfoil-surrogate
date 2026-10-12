"""
Are two out-of-fold prediction files the same predictions?

    uv run scripts/compare_oof.py NEW OLD
    uv run scripts/compare_oof.py NEW OLD --trees NEW_DIAG OLD_DIAG     # the GBM
    uv run scripts/compare_oof.py NEW OLD --tol 0                       # exit 1 unless identical

M4 week 2. Every gate since M3 has asked this with a pasted block of Python;
this is that block, kept. NEW may hold only some of OLD's folds (a --folds
run): OLD is cut to the folds NEW has. Rows are matched on (airfoil, re, alpha),
never on position.

Prints, per target, the largest |difference| between the two files' predictions
and the two MAEs. What to expect:
  linear, any MLP   0.0 on the development machine (bit-reproducible)
  gbm               up to ~4e-3 on single rows, MAE equal to ~1e-6, and the
                    tree counts (--trees) identical: LightGBM is not bit-for-bit
                    from run to run (NOTES.md, 21 Sep)
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

KEY = ["airfoil", "re", "alpha"]
TARGETS = ["cl", "log10_cd", "cm"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("new")
    ap.add_argument("old")
    ap.add_argument("--trees", nargs=2, metavar=("NEW_DIAG", "OLD_DIAG"),
                    help="two GBM diag CSVs: are the tree counts per fold and target identical?")
    ap.add_argument("--tol", type=float, default=None,
                    help="exit 1 if any prediction differs by more than this")
    args = ap.parse_args()

    new, old = pd.read_parquet(args.new), pd.read_parquet(args.old)
    folds = sorted(int(f) for f in new["fold"].unique())
    old = old[old["fold"].isin(folds)]
    m = new.merge(old, on=KEY, suffixes=("_new", "_old"), validate="one_to_one")
    assert len(m) == len(new) == len(old), (
        f"row sets differ: {len(new):,} new, {len(old):,} old, {len(m):,} in common")

    print(f"{len(m):,} rows, folds {folds}")
    worst = 0.0
    for t in TARGETS:
        d = float(np.abs(m[f"{t}_pred_new"] - m[f"{t}_pred_old"]).max())
        mae_new = float(np.abs(m[f"{t}_pred_new"] - m[f"{t}_new"]).mean())
        mae_old = float(np.abs(m[f"{t}_pred_old"] - m[f"{t}_old"]).mean())
        print(f"  {t:<9} max |new - old| {d:.3e}    MAE new {mae_new:.6f}  old {mae_old:.6f}"
              f"  (diff {abs(mae_new - mae_old):.1e})")
        worst = max(worst, d)

    if args.trees:
        a, b = (pd.read_csv(p).groupby(["fold", "target"])["trees"].first() for p in args.trees)
        b = b[b.index.get_level_values("fold").isin(folds)]
        same = a.sort_index().equals(b.sort_index())
        print(f"  tree counts: {'identical' if same else 'DIFFERENT'} ({len(a)} fits)")
        if not same:
            print(pd.DataFrame({"new": a, "old": b}).to_string())

    if args.tol is not None and worst > args.tol:
        raise SystemExit(f"FAILED: predictions differ by up to {worst:.3e} (tolerance {args.tol:g})")


if __name__ == "__main__":
    main()
