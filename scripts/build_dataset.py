"""
Join polars + QC + geometry + folds into the single table every M3 model
trains on.

Session C, M3 week 1. Reads four files, writes one Parquet. Nothing here
decides anything: every modelling choice (which rows, which targets, which
features) was fixed in NOTES.md on Monday and is spelled out in the
constants below.

    uv run scripts/build_dataset.py
    uv run scripts/build_dataset.py --check      # verify existing, no write

Output: data/processed/m3_dataset_<DATA_VERSION>.parquet (versions.py);
v1 is ~295,653 rows. Regenerable, so it lives in data/ and stays gitignored --
unlike the fold file, which is the anchor it depends on.

WHICH AIRFOILS. The version's manifest (versions.MANIFEST) decides, not the
fold file. v1's manifest is the list XFOIL ran on; v2's is a strict subset of it
(build_manifest.py asserts that), so v2 reuses v1's polars, geometry and folds
and only drops airfoils. For v1 the manifest filter below is a no-op.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from make_folds import read_manifest
from versions import DATA_VERSION, DATASET, MANIFEST

# Inputs -- shared by every data version, never rewritten for v2.
POLARS = Path("data/processed/m2_polars_v1.csv")
QC = Path("data/processed/qc_m2_polars_v1.csv")
GEOMETRY = Path("data/processed/geometry_cst18_v1.csv")
FOLDS = Path("configs/m3_folds_v1.csv")
SHAPE_CHECK = Path("data/processed/cst_shape_check_v1.csv")
#note that out in PARQUET format
OUT = DATASET

# How many airfoils each version's manifest names. The count catches HOW MANY
# changed; the named sets below catch WHICH. Fill in v2 once build_manifest.py
# has written its manifest -- until then building v2 stops and says so.
MANIFEST_AIRFOILS = {"v1": 1628, "v2": 1625}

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

# Reconstructions that are not airfoils. From cst_shape_check.py's census of
# every CST fit on a dense grid: max thickness above SHAPE_T_MAX, or the surfaces
# crossing by more than |SHAPE_CROSS| anywhere between 2% and 98% chord. Named
# per version, like DEAD_AIRFOILS, so a change is a named difference and never
# a silent count. See NOTES.md 23 Sep.
#   v1: exactly the two Boeing 707 sections whose .dat files have no points aft
#       of 60% (b707b, gap 0.40) and 70% (b707c, gap 0.30) chord. The fit
#       invented the rest -- a hump to y = 1.05, surfaces crossing by 0.30 --
#       with fit_max_dy 0.0011 and 0.0015, blind because it is measured only at
#       the file's own points. XFOIL splined its own guess across the same gap.
#   v2: none. build_manifest.py's sparse-coverage screen removes them at the
#       source; this is the check that it did.
# The next-worst reconstructions sit far from both cuts: thickest 0.30
# (ah93w300, a genuinely 30%-thick section), deepest crossing -0.0015 (m9).
SHAPE_T_MAX = 0.5
SHAPE_CROSS = -0.01
NOT_AIRFOILS = {
    "v1": {"b707b.dat", "b707c.dat"},
    "v2": set(),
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
    manifest = set(read_manifest(MANIFEST))
    unrun = manifest - set(polars["airfoil"])
    assert not unrun, (
        f"{MANIFEST} names {len(unrun)} airfoils XFOIL never ran, e.g. "
        f"{sorted(unrun)[:5]} -- a later manifest must be a subset of v1's"
    )
    polars = polars[polars["airfoil"].isin(manifest)]      # no-op for v1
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
    # Reads the version's manifest rather than trusting MANIFEST_AIRFOILS, so a
    # change to the manifest shows up here too.
    manifest = set(read_manifest(MANIFEST))
    expected_n = MANIFEST_AIRFOILS[DATA_VERSION]
    assert expected_n is not None, (
        f"{MANIFEST} names {len(manifest)} airfoils. Check that against "
        f"build_manifest.py's printout, then set MANIFEST_AIRFOILS['{DATA_VERSION}']."
    )
    assert len(manifest) == expected_n, (
        f"{MANIFEST} has {len(manifest)} airfoils, expected {expected_n}"
    )
    fold_file = set(pd.read_csv(FOLDS)["airfoil"])
    assert manifest <= fold_file, (
        f"{len(manifest - fold_file)} manifest airfoils have no fold"
    )

    # Dead = in the manifest, no converged row. v1 fixed the set; a later
    # manifest can only have dropped some of it, never added or revived one.
    dead = manifest - set(df["airfoil"])
    expected_dead = DEAD_AIRFOILS & manifest
    assert dead == expected_dead, (
        f"dead set changed: newly dead {sorted(dead - expected_dead)}, "
        f"revived {sorted(expected_dead - dead)}"
    )
    if DEAD_AIRFOILS - manifest:
        print(f"dead airfoils this manifest excludes up front: "
              f"{sorted(DEAD_AIRFOILS - manifest)}")

    # Every reconstruction in the dataset is an airfoil -- except the ones this
    # version names. For v2 that is none.
    shape = pd.read_csv(SHAPE_CHECK).set_index("airfoil")
    shape = shape.loc[sorted(set(df["airfoil"]))]
    bad = set(shape.index[(shape["t_max"] > SHAPE_T_MAX)
                          | (shape["t_min_interior"] < SHAPE_CROSS)])
    expected_bad = NOT_AIRFOILS[DATA_VERSION]
    assert bad == expected_bad, (
        f"non-airfoil reconstructions changed: new {sorted(bad - expected_bad)}, "
        f"gone {sorted(expected_bad - bad)}"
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

    print(f"data {DATA_VERSION}: {len(df):,} rows  {df['airfoil'].nunique()} airfoils "
          f"({len(manifest)} manifest - {len(dead)} dead)  "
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