"""
Join polars + QC + geometry + folds into the single table every M3 model
trains on.

Session C, M3 week 1. Reads four files, writes one Parquet. Nothing here
decides anything: every modelling choice (which rows, which targets, which
features) was fixed in NOTES.md on Monday and is spelled out in the
constants below.

    uv run scripts/build_dataset.py
    uv run scripts/build_dataset.py --check      # verify existing, no write

Output: data/processed/m3_dataset_v1.parquet, ~295,653 rows.
Regenerable, so it lives in data/ and stays gitignored -- unlike the fold
file, which is the anchor it depends on.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

POLARS = Path("data/processed/m2_polars_v1.csv")
QC = Path("data/processed/qc_m2_polars_v1.csv")
GEOMETRY = Path("data/processed/geometry_cst18_v1.csv")
FOLDS = Path("configs/m3_folds_v1.csv")
#note that out in PARQUET format
OUT = Path("data/processed/m3_dataset_v1.parquet")

MANIFEST_AIRFOILS = 1628

# Airfoils that converged NOWHERE: 0 of 205 rows across all 5 Re and 41 alpha.
# Not a thinness effect -- t/c runs 4.4% to 27.9% here. 65 of their 80 sweeps
# failed outright and only 15 timed out, so XFOIL ran to completion and found
# no solution at any alpha. Five fx6* files share point_count=97 and three
# others share 101, i.e. same digitisation batch; goe451 is also the 2nd-worst
# CST fit in the corpus. Suspect surface quality, not aerodynamics.
# See NOTES.md 16 Sep.
DEAD_AIRFOILS = {
    "bw050209.dat", "dsma523a.dat", "e340.dat", "e341.dat", "fx3.dat",
    "fx61140.dat", "fx61163.dat", "fx62k131.dat", "fx63147.dat",
    "fx69274.dat", "goe451.dat", "kenmar.dat", "la203a.dat",
    "marsden.dat", "mh150.dat", "strand.dat",
}

# 18 CST + log10(Re) + alpha. Nothing else. No engineered thickness or camber
# in v1 -- a GBM can find them, and week 3 says whether to add them.
#U and L are the upper and lower geometry parameters
CST_COLS = [f"u{i}" for i in range(8)] + [f"l{i}" for i in range(8)] + \
           ["le_weight", "te_thickness"]
FEATURES = CST_COLS + ["log10_re", "alpha"]

# cd spans more than an order of magnitude across Re. Train on the log so the
# model does not spend its capacity on the drag bucket at low Re and get the
# polar's floor wrong at high Re. Report in original units.
TARGETS = ["cl", "log10_cd", "cm"]

# Carried through for stratified error tables and for week 3. NOT features:
# norm_rotation_deg describes a disagreement between two coordinate frames,
# not the airfoil, and a model given it would learn to correct an artifact.
#
# Two stall columns, deliberately. They answer different questions:
#   sweep_reaches_stall  per (airfoil, re) -- did this sweep get past the CL
#                        peak at all? Broadcast to all 41 rows.
#   post_stall           per row -- is THIS alpha above the peak?
METADATA = [
    "airfoil", "re", "fold",
    "converged_via", "timed_out",
    "cl_zigzag", "cd_zigzag", "slope_r2", "rows_above_peak",
    "sweep_reaches_stall", "post_stall",
    "fit_max_dy", "norm_rotation_deg",
]


def load_and_join() -> pd.DataFrame:
    """Return one row per (airfoil, alpha, re), all four sources joined.

    polars   -> data/processed/m2_polars_v1.csv    one row per (airfoil, re, alpha)
    qc       -> data/processed/qc_m2_polars_v1.csv one row per (airfoil, re)
    geometry -> data/processed/geometry_cst18_v1.csv  one row per airfoil
    folds    -> configs/m3_folds_v1.csv               one row per airfoil

    All four key on `airfoil` carrying the .dat suffix. Join on (airfoil, re)
    for qc and on airfoil alone for the other two.

    Use how="left" from polars and let the assertions catch a miss -- an inner
    join would silently drop rows and the count would still look plausible.
    """
    polars = pd.read_csv(POLARS)
    qc = pd.read_csv(QC)
    geometry = pd.read_csv(GEOMETRY)
    folds = pd.read_csv(FOLDS)

    n = len(polars)
    df = polars.merge(qc, on=["airfoil", "re"], how="left", suffixes=("", "_qc"))
    assert len(df) == n, f"qc join fanned out: {n} -> {len(df)}"

    df = df.merge(geometry, on="airfoil", how="left")
    assert len(df) == n, f"geometry join fanned out: {n} -> {len(df)}"

    df = df.merge(folds, on="airfoil", how="left")
    assert len(df) == n, f"folds join fanned out: {n} -> {len(df)}"

    return df


def build_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add the derived columns, then filter to converged rows.

    Order matters:

      log10_re             log10 of the Reynolds column.
      sweep_reaches_stall  rows_above_peak > 0. A SWEEP property: one number
                           per (airfoil, re), broadcast by the merge to all 41
                           rows. There is no post_stall column in the QC file.
      converged            keep only converged rows.
      log10_cd             AFTER the filter: cd is NaN on unconverged rows, and
                           log10 of a NaN is a warning you do not want to learn
                           to ignore.
      post_stall           AFTER the filter, for the same reason -- the CL peak
                           is located among CONVERGED rows only. A ROW property:
                           is this alpha above its own sweep's peak?

    mach and n_panels are constant across the whole dataset, so they are
    provenance, not features -- left out of FEATURES entirely.
    """
    # Compute derived columns and filter to converged rows.
    # log10_re must be computed first because it is independent of the converged filter.
    df["log10_re"] = np.log10(df["re"])
    #determine sweep-level stall flag from rows_above_peak > 0
    df["sweep_reaches_stall"] = df["rows_above_peak"] > 0
    #filter only converged rows. .copy() because everything below assigns onto
    #this frame, and df[mask] is a slice
    df = df[df["converged"]].copy()
    # use log10_cd only after filtering to converged rows, because cd is NaN on unconverged rows.
    #transform the cd column to its base-10 logarithm
    df["log10_cd"] = np.log10(df["cd"])

    #row-level stall flag: alpha of peak cl within each (airfoil, re), then
    #compare each row's own alpha against it. transform broadcasts the
    #per-group scalar back over the group's rows without a second merge.
    alpha_at_peak = (
        df.loc[df.groupby(["airfoil", "re"])["cl"].idxmax()]
        .set_index(["airfoil", "re"])["alpha"]
    )
    df["post_stall"] = df["alpha"] > df.set_index(["airfoil", "re"]).index.map(alpha_at_peak)

    return df


def verify(df: pd.DataFrame) -> None:
    """Assertions that outlive this script."""
    #look for NaNs in the input information
    assert df[FEATURES].notna().all().all(), (
        f"NaN in features: {df[FEATURES].isna().sum().loc[lambda s: s > 0].to_dict()}"
    )
    #look for NaNs in the output informations
    assert df[TARGETS].notna().all().all(), (
        f"NaN in targets: {df[TARGETS].isna().sum().loc[lambda s: s > 0].to_dict()}"
    )

    # A count catches a change in HOW MANY airfoils died. The set catches a
    # SWAP -- 16 in, 16 out, different names, same count, different dataset.
    # Reads the manifest rather than trusting MANIFEST_AIRFOILS, so a change
    # to the manifest shows up here too.
    manifest = {
        f"{line.strip().removesuffix('.dat')}.dat"
        for line in FOLDS.read_text().splitlines()[1:]
        if line.strip()
        for line in [line.split(",")[0]]
    }
    assert len(manifest) == MANIFEST_AIRFOILS, (
        f"fold file has {len(manifest)} airfoils, expected {MANIFEST_AIRFOILS}"
    )
    dead = manifest - set(df["airfoil"])
    assert dead == DEAD_AIRFOILS, (
        f"dead set changed: newly dead {sorted(dead - DEAD_AIRFOILS)}, "
        f"revived {sorted(DEAD_AIRFOILS - dead)}"
    )

    #non-finite value assertion
    assert np.isfinite(df[FEATURES + TARGETS].to_numpy()).all(), "non-finite value"

    # Every row's fold must equal its airfoil's fold. If the geometry join
    # fanned out, or a fold was assigned per-row somewhere, this catches it.
    per_airfoil = df.groupby("airfoil")["fold"].nunique()
    assert (per_airfoil == 1).all(), (
        f"{(per_airfoil > 1).sum()} airfoils span multiple folds"
    )

    # A row can only be post_stall if its sweep reached stall at all.
    assert not (df["post_stall"] & ~df["sweep_reaches_stall"]).any(), (
        "post_stall row in a sweep that never peaked"
    )

    # The leak check, at the row level this time. Never delete this.
    for k in sorted(df["fold"].unique()):
        test = set(df.loc[df["fold"] == k, "airfoil"])
        train = set(df.loc[df["fold"] != k, "airfoil"])
        assert not (test & train), f"fold {k}: {len(test & train)} airfoils on both sides"

    print(f"{len(df):,} rows  {df['airfoil'].nunique()} airfoils "
          f"({MANIFEST_AIRFOILS} manifest - {len(dead)} dead)  "
          f"{len(FEATURES)} features  {len(TARGETS)} targets")
    print(f"per fold: {df.groupby('fold').size().tolist()}")
    print(f"per Re:   {df.groupby('re').size().to_dict()}")
    print(f"converged_via: {df['converged_via'].value_counts().to_dict()}")
    print(f"sweep_reaches_stall: {df['sweep_reaches_stall'].sum():,} rows  "
          f"post_stall: {df['post_stall'].sum():,} rows")
    print("\ncd, original units:")
    print(df["log10_cd"].pipe(lambda s: 10 ** s).describe().to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="verify the existing Parquet instead of rebuilding")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    if args.check:
        verify(pd.read_parquet(args.out))
        return

    df = build_columns(load_and_join())
    missing = [c for c in METADATA if c not in df.columns]
    assert not missing, f"METADATA columns absent: {missing}"
    df = df[METADATA + FEATURES + TARGETS]

    verify(df)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()