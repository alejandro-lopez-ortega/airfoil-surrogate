"""Build the M2 airfoil manifest from the geometry audit.

Reads data/processed/uiuc_audit.csv and splits 1,665 UIUC files into accepted
and excluded, writing three artifacts:

    configs/airfoils_m2.txt        one filename per line, feeds run_batch.py
                                   --airfoils; '#' comments carry provenance
    data/processed/m2_included.csv accepted, with the audit columns that
                                   justified acceptance
    data/processed/m2_excluded.csv excluded, one row per file, with a reason
                                   string AND one boolean column per screen

EVERY CRITERION IS GEOMETRIC AND A PRIORI.

Each one is computable from the .dat file before XFOIL runs. Nothing is
excluded because it hung, failed to converge, or produced an odd polar --
that would be selection on the outcome, and the convergence rate in the data
card would stop meaning anything. m7 and rc0864c hang at some Re and not
others; they stay in, the 10 s timeout bounds their cost, and A2 gives them
their full alpha grid flagged. A solver failure is data M3's confidence head
needs, not waste.

The screens OVERLAP -- ah93w480b is both >30% thick and has the corpus's
largest TE gap. So per-screen counts sum to more than the exclusion total,
and both numbers are reported. The data card needs the breakdown, not just
the total.

VERSIONS. v1 (configs/airfoils_m2.txt) is the list XFOIL ran on and is never
rewritten -- this script refuses to overwrite an existing manifest. v2 adds two
point-coverage screens, sparse_te and sparse_interior (23-24 Sep, see the
constants), and is written to its own file with --parent pointing at v1: every
v2 airfoil must be a v1 airfoil and everything v1 had that v2 lacks must carry
one of the new flags, so v2 reuses v1's
polars and no XFOIL rerun is needed. --tag keeps the two versions' included /
excluded CSVs apart.

Usage:
    # v1, as run in M2
    uv run scripts/build_manifest.py \
        --audit data/processed/uiuc_audit.csv \
        --raw-dir data/raw/uiuc \
        --manifest configs/airfoils_m2.txt \
        --out-dir data/processed

    # v2
    uv run scripts/build_manifest.py \
        --manifest configs/airfoils_m2_v2.txt --parent configs/airfoils_m2.txt \
        --tag m2_v2
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import pandas as pd

# --- thresholds -----------------------------------------------------------
# Both from Session J/K. The floor exists for sc20402 (2.0% t/c, 3/41 points
# converged at Re=1e6). The ceiling is the ONLY defence against mode 3 fiction
# -- fx79w660a at 66% t/c "converges" at all 41 alphas and returns a CL curve
# that rises, falls and rises again (valley_depth 0.1545 vs <=0.010 for
# everything else). Independent support on 2026-09-09: the thickest sections
# are also the largest-TE-gap sections, so both are measuring the same thing
# -- geometry well outside what an integral BL method was built for.
THICKNESS_MIN = 0.04
THICKNESS_MAX = 0.30

# Point coverage (23-24 Sep). TWO screens, because where a gap sits matters more
# than how long it is. CST's class function x**0.5 * (1 - x) is zero at the TE,
# so the TE point carries no shape information: a gap running from the last real
# point to the TE is polynomial EXTRAPOLATION, a gap with points on both sides is
# interpolation (audit_uiuc._gap_parts). Found by noticing that the 707 gaps are
# the only ones that run all the way to the trailing edge.
#
# Both as a fraction of chord. YOURS to set, each after looking at its own
# distribution in the audit; until then this script stops.
#
# Dose-response: five complete UIUC files, the same gap planted both ways and
# refitted with fit_cst.fit_one; largest fit-vs-true distance inside the gap:
#     gap         0.10     0.15         0.20         0.30         0.40
#     interior   <=0.004  <=0.003      <=0.003      0.004-0.015  0.017-0.068
#     terminal   <=0.005  0.003-0.010  0.008-0.019  0.036-0.137  0.16-1.08
# b707a with a terminal 0.40 gap invents 1.075 of chord; the real b707b's hump
# is 1.054. fit_max_dy was flat across every case: it measures only at points.
#
# Corpus, 1,628 v1 airfoils, max_gap before the split: median 0.054, 99th pct
# 0.113; tail b737b .162, b737a .186, goe711 .200, n8h12 .202, du861372 .205,
# b737c .217 (all six overlays clean), then b707c .300, e49 .338, b707b .401.
#
# Chosen 24 Sep on the split distributions, 1,628 v1 airfoils:
#   term_gap  99th pct 0.100; the cluster of files whose last point sits at 90%
#             chord tops out at 0.101 (dose-response: at the fit's own noise).
#             Then NOTHING until b707c 0.300, b707b 0.401. The cut sits mid-band,
#             where the terminal dose-response departs from noise.
#   int_gap   99th pct 0.111; b737b .162, b737a .186, goe711 .200, n8h12 .202,
#             du861372 .205, b737c .217 -- all six overlays clean. Then nothing
#             until e49 .338. The cut sits past every file verified clean and
#             before the interior dose-response departs (0.30).
#   le_gap    max 0.026 (clarkk): every file is dense at the leading edge. No
#             screen needed; recorded so that stays checked.
TERM_GAP_MAX = 0.15
INT_GAP_MAX = 0.25


# ---------------------------------------------------------------------------
# criteria -- TODO
# ---------------------------------------------------------------------------
# Each takes the whole audit frame and returns a boolean Series, True = EXCLUDE.
# Index-aligned to `d`. Keep them independent: an airfoil may trip several, and
# the reason string is built from all of them.
#
# NaN TRAP: `d.max_thickness < 0.04` is False when max_thickness is NaN, so a
# file the audit could not measure would slip through as accepted. That is what
# c_no_thickness exists to catch. It fires on exactly one file, naca1 (the
# NACA-1 cowl, a single surface with nothing to measure a thickness between),
# which open_contour also catches. Anything beyond naca1 means the audit
# failed on a file and you want to know.

def c_multi_element(d: pd.DataFrame) -> pd.Series:
    """Slotted / multi-body configurations. EXPECT 4:
    30p-30n, cap21c, k2, raf6prop_sm."""
    return d.n_elements > 1


def c_not_normalized(d: pd.DataFrame) -> pd.Series:
    """Chord is not [0, 1]. EXPECT 9, of which 7 are individual ELEMENTS of
    slotted configs distributed as separate files -- each is a valid closed
    contour so n_elements == 1 and the multi-element screen cannot see them:
    30p-30n-slat/-main/-flap, r1145msm/msf, ua79sfm/sff. Plus e664ex (chord
    overruns to 1.2) and 30p-30n itself."""
    return ~d.is_normalized


def c_open_contour(d: pd.DataFrame) -> pd.Series:
    """Endpoints at different chord stations. EXPECT 3, all already caught by
    the two screens above except naca1 -- 'NACA-1 COWL', a nacelle inlet lip:
    single surface running (1,1) -> (0,0), te_gap = sqrt(2). Not an airfoil."""
    return d.is_open_contour


def c_too_thin(d: pd.DataFrame) -> pd.Series:
    """max_thickness < THICKNESS_MIN. EXPECT 12 beyond the structural set."""
    return d.max_thickness < THICKNESS_MIN


def c_too_thick(d: pd.DataFrame) -> pd.Series:
    """max_thickness > THICKNESS_MAX. EXPECT 12 beyond the structural set:
    ah93w480b, ah94w301, e862, e863, e864, fx77w343, fx79w470a, fx79w660a,
    goe570, griffith30SymSuction, hs1430, mi-strut1."""
    return d.max_thickness > THICKNESS_MAX


def c_sparse_te(d: pd.DataFrame) -> pd.Series:
    """term_gap > TERM_GAP_MAX -- nothing between the last real point and the
    trailing edge, so the CST fit extrapolates and XFOIL's spline guesses.
    Added 24 Sep (M3 week 2); found through the MLP's predictions on b707b
    (cd ~ 5.5e11) and b707c, but geometric and blind to every outcome, like
    THICKNESS_MAX before it. EXPECT 2: b707b (0.401), b707c (0.300) -- both
    with nothing between 60% / 70% chord and the trailing edge."""
    assert TERM_GAP_MAX is not None, (
        "TERM_GAP_MAX is unset. Look at the term_gap distribution in the audit, "
        "choose the cut, and record why beside the constant."
    )
    return d.term_gap > TERM_GAP_MAX


def c_sparse_interior(d: pd.DataFrame) -> pd.Series:
    """int_gap > INT_GAP_MAX -- a stretch inside the chord with no points. The
    fit interpolates across it, roughly ten times more gently than it
    extrapolates past the last point, hence the looser cut. EXPECT 1: e49
    (0.338) -- 24 points, lower surface empty from 45% to 79% chord."""
    assert INT_GAP_MAX is not None, (
        "INT_GAP_MAX is unset. Look at the int_gap distribution in the audit, "
        "choose the cut, and record why beside the constant."
    )
    return d.int_gap > INT_GAP_MAX


def c_no_thickness(d: pd.DataFrame) -> pd.Series:
    """max_thickness is NaN -- the audit could not measure the section.
    EXPECT 1: naca1, a nacelle-inlet cowl drawn as a single surface (also
    open_contour; data card §5). Any other file firing here means the audit
    failed on it: investigate the file rather than the threshold."""
    return d.max_thickness.isna()


# Order matters only for the reason string's readability.
CRITERIA = (
    ("multi_element", c_multi_element),
    ("not_normalized", c_not_normalized),
    ("open_contour", c_open_contour),
    ("too_thin", c_too_thin),
    ("too_thick", c_too_thick),
    ("no_thickness", c_no_thickness),
    ("sparse_te", c_sparse_te),
    ("sparse_interior", c_sparse_interior),
)

# The screens added since v1. A later manifest may drop an airfoil only through one of these.
NEW_SCREENS = ("sparse_te", "sparse_interior")

# Audit columns worth carrying into the two outputs for later reference.
KEEP_COLS = ("filename", "max_thickness", "x_max_thickness", "max_camber",
             "point_count", "n_elements", "te_gap", "is_blunt_te",
             "term_gap", "int_gap", "le_gap", "max_gap")


# ---------------------------------------------------------------------------
# assembly
# ---------------------------------------------------------------------------

def apply_criteria(d: pd.DataFrame) -> pd.DataFrame:
    """One boolean column per screen, index-aligned to `d`.

    fillna(False) is deliberate: a criterion that returns NaN for a file has
    not decided anything, and only c_no_thickness is allowed to exclude on
    missing data. Everything else defaults to 'keep'.
    """
    return pd.DataFrame(
        {name: fn(d).reindex(d.index).fillna(False).astype(bool)
         for name, fn in CRITERIA},
        index=d.index,
    )


def build(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns (included, excluded, flags). Sorted by filename for
    determinism -- the manifest must be byte-identical across runs."""
    #order by filename so the manifest is deterministic across runs, reset index to avoid carrying the old index into the output
    d = d.sort_values("filename").reset_index(drop=True)
    # apply the criteria to the audit dataframe, returns a dataframe of boolean flags for each criterion
    flags = apply_criteria(d)

    #if any of the criteria are True for a given row, that row is excluded.
    excl_mask = flags.any(axis=1)

    reason = flags.apply(lambda r: ";".join(flags.columns[r.to_numpy()]), axis=1)

    keep = [c for c in KEEP_COLS if c in d.columns]
    included = d.loc[~excl_mask, keep].reset_index(drop=True)
    excluded = (d.loc[excl_mask, keep]
                .assign(reason=reason[excl_mask])
                .join(flags[excl_mask])
                .reset_index(drop=True))
    return included, excluded, flags


def write_manifest(path: Path, included: pd.DataFrame, n_total: int,
                   flags: pd.DataFrame, audit_path: Path,
                   parent: Path | None = None) -> None:
    """Plain filenames, one per line. The '#' header is provenance and is
    stripped by load_airfoil_profiles, so run_batch.py reads it directly."""
    n_excl = int(flags.any(axis=1).sum())
    per = "; ".join(f"{c} {int(flags[c].sum())}" for c in flags.columns
                    if int(flags[c].sum()))
    head = [
        "# M2 airfoil manifest -- generated by scripts/build_manifest.py",
        f"# generated : {date.today().isoformat()}",
        f"# source    : {audit_path} ({n_total} files)",
        f"# excluded  : {n_excl}  ({per})",
        "#             screens overlap, so the per-screen counts sum high",
        f"# accepted  : {len(included)}",
        "#",
        "# Every criterion is geometric and a priori. Nothing is excluded for",
        "# hanging or failing to converge -- see build_manifest.py docstring.",
    ]
    if parent is not None:
        head += [
            f"# subset of : {parent} -- polars, geometry and folds reused;",
            "#             no XFOIL rerun (build_manifest.py checks the subset)",
        ]
    head += [""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(head) + "\n".join(included.filename) + "\n")


def check_subset(included: pd.DataFrame, flags: pd.DataFrame,
                 d: pd.DataFrame, parent: Path) -> None:
    """A later manifest may only DROP airfoils from its parent, and only through
    the screens added since (NEW_SCREENS). Anything else means the audit or an older screen
    changed underneath -- stop, rather than build a dataset on it."""
    from make_folds import read_manifest
    old = set(read_manifest(parent))
    new = set(included.filename)
    added = new - old
    assert not added, f"{len(added)} airfoils not in {parent}: {sorted(added)[:5]}"
    dropped = old - new
    d = d.sort_values("filename").reset_index(drop=True)
    by_name = flags.set_index(d["filename"])
    other = [f for f in dropped if not by_name.loc[f, list(NEW_SCREENS)].any()]
    assert not other, (
        f"{len(other)} dropped for a reason other than {NEW_SCREENS}: "
        f"{sorted(other)[:5]} -- an older screen or the audit changed"
    )
    print(f"subset of {parent}: {len(old)} -> {len(new)}, "
          f"dropped {sorted(dropped)}")


def main() -> int:
    #the description is the first line of the docstring, which is the first line of this file when invoking --help
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--audit", type=Path,
                    default=Path("data/processed/uiuc_audit.csv"))
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw/uiuc"),
                    help="checked so the manifest cannot name a missing file")
    ap.add_argument("--manifest", type=Path,
                    default=Path("configs/airfoils_m2.txt"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--re-count", type=int, default=5,
                    help="only used to print the resulting job count")
    ap.add_argument("--parent", type=Path, default=None,
                    help="the manifest this one must be a subset of (v2: v1's)")
    ap.add_argument("--tag", default="m2",
                    help="prefix for the included/excluded CSVs (v2: m2_v2)")
    args = ap.parse_args()

    if args.manifest.exists():
        raise SystemExit(
            f"{args.manifest} exists. Refusing to overwrite -- datasets and "
            f"results are keyed to it. Delete it deliberately, or write a new "
            f"version.")

    #convert the audit csv into a dataframe, then build the included and excluded dataframes and the flags dataframe
    d = pd.read_csv(args.audit)
    #main driver function that builds the included, excluded, and flags dataframes from the audit dataframe
    included, excluded, flags = build(d)
    if args.parent is not None:
        check_subset(included, flags, d, args.parent)

    # Check explicitly that every filename in the manifest exists in the raw directory. 
    # This is a sanity check to ensure that the manifest does not reference any files 
    # that are missing from the raw data directory.
    missing = [f for f in included.filename if not (args.raw_dir / f).is_file()]
    if missing:
        raise SystemExit(f"manifest names {len(missing)} missing files: "
                         f"{missing[:5]}")

    #verify that the output directory exists, and if not, create it. 
    # Then write the included and excluded dataframes to CSV files in the output directory. 
    # Finally, write the manifest file with the included filenames and provenance information.
    args.out_dir.mkdir(parents=True, exist_ok=True)
    included.to_csv(args.out_dir / f"{args.tag}_included.csv", index=False)
    excluded.to_csv(args.out_dir / f"{args.tag}_excluded.csv", index=False)
    write_manifest(args.manifest, included, len(d), flags, args.audit, args.parent)

    print(f"audit {args.audit}  {len(d)} files")
    for c in flags.columns:
        print(f"  {c:16s} {int(flags[c].sum()):5d}")
    print(f"  {'-'*16} {'-'*5}")
    print(f"  {'excluded':16s} {int(flags.any(axis=1).sum()):5d}"
          "   (screens overlap; sum above is higher)")
    print(f"  {'ACCEPTED':16s} {len(included):5d}"
          f"   -> {len(included)*args.re_count} jobs at {args.re_count} Re")
    print(f"\n{args.manifest}\n{args.out_dir / f'{args.tag}_included.csv'}"
          f"\n{args.out_dir / f'{args.tag}_excluded.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())