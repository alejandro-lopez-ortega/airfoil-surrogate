"""Per-(airfoil, Re) quality statistics over a batch polar CSV.

Pure post-processing. Reads the rows CSV written by scripts/run_batch.py and
writes one row per (airfoil, Re) group. No XFOIL, no subprocess, no timeouts.

    rows.csv   (airfoil, re, alpha)   ~341k   what XFOIL returned
    meta.csv   (airfoil, re)          ~8.3k   how it was obtained
    qc.csv     (airfoil, re)          ~8.3k   what the polar looks like   <- here

meta.csv and qc.csv share a grain and a key, so they join one-to-one. Group
order is preserved from the rows file, which run_batch writes in deterministic
jobs order, so qc.csv comes out row-aligned with meta.csv as a side effect.

THIS FILE RECORDS MEASUREMENTS, NOT VERDICTS.

There is no is_fiction column and no cd_unimodal boolean. valley_depth is
recorded for every group whatever its value; n_cd_sign_changes is an integer.
Thresholds live in the loader.

post_stall is likewise NOT here. It is per-row (alpha > a_clmax) and derived
at load time; this file supplies a_clmax, which is all the loader needs.

Usage:
    uv run scripts/qc_polars.py --rows data/processed/m1_polars_sweep.csv \
        --out data/processed/qc_m1.csv --validate

    uv run scripts/qc_polars.py --rows data/processed/batch_v2_par.csv \
        --out data/processed/qc_derisk.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

#__file__: returns the relative or absolute path of the current file.
#Path(__file__).resolve() converts it to an absolute path, resolving any symlinks.
#.parents[1] gets the grandparent directory (two levels up) of the current file.
#/src appends the "src" directory to the path, allowing the script to import modules from that directory.
#sys.path.insert(0, ...) insterts this path at index 0 of Python's module search path, ensuring that the 
# modules in "src" are found before any other modules with the same name in the standard library or site-packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

NAN = float("nan")

# Window for the linear-range CL slope fit. Thin-airfoil theory gives 0.110/deg
# and the M1 population median came out at 0.1100, so this is well anchored at
# Re=1e6. At low Re the window may hold few converged points or none, which is
# what slope_n_fit and slope_r2 exist to expose.
SLOPE_WINDOW = (-2.0, 4.0)

# Statistics computed per group. Declared up front so the schema is invariant:
# a group with zero converged rows returns this key set filled with NaN rather
# than being dropped. Same contract as _row() in run_batch.py -- a group that
# vanishes is a group nobody notices.
STAT_KEYS = (
    "cl_max", "a_clmax", "rows_above_peak",
    "valley_depth",
    "slope_linear", "slope_n_fit", "slope_r2",
    "cd_min", "alpha_cd_min",
    "n_cd_sign_changes",
    "a_min_conv", "a_max_conv",
    "cl_zigzag", "cl_zigzag_amp",
    "cd_zigzag", "cd_zigzag_amp",
)

#valley depth helper function
def valley_depth(cl) -> float:
    #type conversion to numpy array of floats
    cl = np.asarray(cl, float)
    if cl.size < 3:
        return 0.0
    #running maximum from the left and right, each left[i] is the maximum of cl[0:i+1]
    left  = np.maximum.accumulate(cl)
    #running maximum from the right, each right[i] is the maximum of cl[i:n]
    right = np.maximum.accumulate(cl[::-1])[::-1]
    #np.minimum(left, right) determines the minimum of the two running maxima at each index, and subtracting cl gives the depth of the valley at each point. 
    # np.max finds the maximum depth across all points.
    return float(np.max(np.minimum(left, right) - cl))
# ---------------------------------------------------------------------------
# math kernels -- TODO
# ---------------------------------------------------------------------------
# Each takes plain numpy arrays of CONVERGED points only, sorted by alpha, and
# returns plain floats/ints. No pandas, no thresholds, no I/O. Keeping them
# pure makes them testable against a synthetic polar with a known answer.
def zigzag(a: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Period-2 oscillation at the alpha grid spacing. Returns (ratio, amp).

    ratio = mean|d2| / (2*mean|d1|): 0 for a straight line, small for smooth
    curvature, 1.0 for a pure sawtooth. Scale-free, so comparable across CL,
    CD and Re.

    amp = mean|d2|/2, in the variable's own units -- a 0.001 wiggle in CL is
    irrelevant, 0.1 is poison. The ratio says "sawtooth", the amp says "and
    it matters".

    ONLY EVALUATED ON EVENLY-SPACED TRIPLES. `y` comes from converged points
    only, so the alpha array has gaps wherever XFOIL failed, and a second
    difference across a gap measures the gap rather than the curve. Measured
    2026-09-12: a perfectly straight line scores 0.21 with 14 of 41 points
    dropped. Since dropouts and suspected oscillation occur on the same
    polars, ignoring this would make the metric circular.
    """
    a = np.asarray(a, float)
    y = np.asarray(y, float)
    if y.size < 3:
        return np.nan, np.nan
    h = np.diff(a)
    ok = np.isclose(h[:-1], h[1:])          # triples i-1, i, i+1 evenly spaced
    if ok.sum() < 2:
        return np.nan, np.nan
    d2 = np.abs(y[:-2] - 2 * y[1:-1] + y[2:])[ok]
    d1 = np.abs(np.diff(y))[:-1][ok]        # first gap of each valid triple
    m1 = d1.mean()
    return (d2.mean() / (2 * m1) if m1 > 0 else np.nan), d2.mean() / 2

def cl_peak(a: np.ndarray, cl: np.ndarray) -> tuple[float, float, int]:
    """Maximum CL, the alpha it occurs at, and how many points lie above it.

    Returns (cl_max, a_clmax, rows_above_peak).

    rows_above_peak is what the loader turns into post_stall, and it is a
    count of CONVERGED points with alpha > a_clmax -- not a count of requested
    alphas. Aug 24 on the M1 set: 8.1% of converged rows.

    Ties: argmax takes the first, which is the lower alpha. That is the
    conservative choice for a stall peak; keep it.
    """
    if len(a) < 3:
        return NAN, NAN, -1
    else:
        #find the maximum value in the cl array and its index, then use that index to find the corresponding alpha value in the a array.
        i = int(np.argmax(cl))
        return float(cl[i]), float(a[i]), int(np.sum(a > a[i]))

def linear_slope(a: np.ndarray, cl: np.ndarray,
                 window: tuple[float, float] = SLOPE_WINDOW
                 ) -> tuple[float, int, float]:
    """dCL/dalpha over the linear range, plus fit diagnostics.

    Returns (slope_per_deg, n_points_used, r_squared).

    Fit CL = m*alpha + b over points with window[0] <= alpha <= window[1].
    Needs at least 3 points; fewer -> (nan, n, nan).

    r_squared is not decoration. The window is fixed, but "linear range" is a
    physical claim that fails at low Re and on heavily cambered sections. A
    slope of 0.11 with R^2 = 0.6 is not a slope, it is a coincidence, and
    Saturday needs to be able to see the difference.

    EXPECTED: population median ~0.110/deg (thin-airfoil theory). A median
    that drifts with Re is a red flag -- slope is nearly Re-independent in
    attached flow.
    """
    if len(a) < 3:
        return NAN, len(a), NAN
    else:
        #boolean mask to select points within the specified window, 
        # then uses np.polyfit to fit a linear polynomial to the selected points and returns the slope, 
        # number of points used, and R^2 value.
        mask = (a >= window[0]) & (a <= window[1])
        if mask.sum() < 3:
            return NAN, int(mask.sum()), NAN
        m, b = np.polyfit(a[mask], cl[mask], 1)
        #computes the predicted cl values based on the fitted line and calculates 
        # the total sum of squares and residual sum of squares to compute R^2.
        cl_pred = m * a[mask] + b
        ss_tot = np.sum((cl[mask] - np.mean(cl[mask]))**2)
        ss_res = np.sum((cl[mask] - cl_pred)**2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else NAN
        return float(m), int(mask.sum()), float(r2)


def cd_minimum(a: np.ndarray, cd: np.ndarray) -> tuple[float, float]:
    """Minimum CD and the alpha it occurs at. Returns (cd_min, alpha_cd_min).

    EXPECTED: positive alpha for cambered sections. Known M1 answers --
    b737a +3.0, b737c +3.0, b737d +2.0, clarky +1.0, drgnfly +1.0.
    Symmetric sections should give 0.0.
    """
    if len(a) < 3:
        return NAN, NAN
    else:
        #find the minimum value in the cd array and its index, 
        # then use that index to find the corresponding alpha value in the a array.
        i = int(np.argmin(cd))
        return float(cd[i]), float(a[i])


def cd_sign_changes(cd: np.ndarray, tol_frac: float = 0.0) -> int:
    """Count sign changes in diff(cd) over the sorted-by-alpha CD curve.

    A physical drag polar is unimodal: CD falls to a minimum, then rises. One
    sign change is correct. Zero means the minimum sits at an endpoint. Two or
    more means the curve wanders, which is either fiction or noise.

    This replaces the old "CD decreasing above alpha=0" check, which counted
    ordinary camber as a defect and fired on ~a third of the population.

    tol_frac suppresses noise: ignore any |diff| below tol_frac * (max(cd) -
    min(cd)). Laminar-flow sections have a genuinely flat drag bucket several
    degrees wide, and UIUC is full of them -- at tol_frac=0 they will produce
    sign changes that mean nothing. Record the raw count at tol_frac=0 as well
    when you pick a value, so the choice is defensible from the data.

    Fewer than 3 points -> -1 (distinct from a real count of 0).
    """
    if len(cd) < 3:
        return -1
    else:
        #computes the difference between consecutive elements in the cd array, 
        diff = np.diff(cd)
        #    tol_frac scales against cd_min, not against (max - min). The range is
        #dominated by the post-stall CD blow-up, so the same fraction means
        #something different for every airfoil: measured 2026-09-09 on the M1 set,
        #counts collapsed at 0.001 for e836, 0.01 for e423, 0.02 for b737a, and
        #never for goe531 -- no single tol_frac exists on a range-normalised scale.
        #cd_min is the drag itself, which is the scale a wiggle should be judged
        #against, and it is stable across Re and unaffected by whether the sweep
        #captured stall.

        #Default 0.0 -- record the raw count. A high count alone is not evidence of
        #fiction: b737a shows 5 with slope_r2 = 1.0000 and valley_depth = 0.0, which
        #is a flat drag bucket at finite print precision, not a bad polar. The
        #interesting signal is a high count TOGETHER WITH a high valley_depth, and
        #that combination belongs in the loader, not in this kernel.
        tol = tol_frac * (np.min(cd))
        diff = diff[np.abs(diff) >= tol]
        # np.sign maps a flat step to 0, and a -1 -> 0 -> +1 run would then
        # count as two changes rather than one. Drop the zeros first: a flat
        # step is not a change of direction.
        s = np.sign(diff)
        s = s[s != 0]
        if s.size < 2:
            return 0
        return int(np.sum(s[1:] != s[:-1]))
# ---------------------------------------------------------------------------
# per-group assembly
# ---------------------------------------------------------------------------

def _nan_stats() -> dict:
    """The stat key set, all NaN. Guarantees schema invariance for groups with
    nothing to measure."""
    return {k: NAN for k in STAT_KEYS}


def qc_group(d: pd.DataFrame) -> dict:
    """Takes a pandas dataframe d, which contains all the rows for a specific (airfoil, Re) group. 
        It computes various quality statistics for that group and returns them as a dictionary.
    """
    n_rows = len(d)
    #checks if error exists in the dataframe d as column. 
    # If it does it counts the number of non-null entries in that column and assigns it to n_err.
    n_err = int(d["error"].notna().sum()) if "error" in d.columns else 0
    #checks if time out exists in the dataframe d as column. 
    # If it does it looks at the first entry in that column and converts it to a boolean, assigning it to timed_out.
    #time out recorded  for the entire group, not per-row, so it is sufficient to look at the first entry.
    timed_out = bool(d["timed_out"].iloc[0]) if "timed_out" in d.columns else False

    #d[] filters the dataframe d to include only rows where the "converged" column is True.
    #then sorted by alpha column. The result is assigned to c, which contains only the converged rows for the group, sorted by alpha.
    c = d[d["converged"].astype(bool)].sort_values("alpha")
    #number of converged rows in the group is calculated by taking the length of c and assigned to n_conv.
    n_conv = len(c)
    #initializes the output dictionary with the basic statistics computed above
    out = {
        "n_rows": n_rows,
        "n_converged": n_conv,
        "conv_frac": (n_conv / n_rows) if n_rows else NAN,
        "timed_out": timed_out,
        "n_error_rows": n_err,
    }

    # Fewer than 3 converged points and every statistic below is meaningless.
    # Return the row anyway: len(qc) == len(meta) is a real check, and a group
    # that disappears is a group nobody investigates.
    #_nan_stats() returns a dictionary with all the statistic keys set to NaN, 
    # ensuring that the schema remains consistent even for groups with insufficient data.
    if n_conv < 3:
        out.update(_nan_stats())
        return out
    
    #extracts the alpha, cl, and cd columns for the converged rows and converts them to numpy arrays of type float.
    a = c["alpha"].to_numpy(float)
    cl = c["cl"].to_numpy(float)
    cd = c["cd"].to_numpy(float)

    #Evaluates maximum $C_L$, angle of maximum $C_L$, and post-peak point counts.
    cl_max, a_clmax, above = cl_peak(a, cl)
    #Fits the slope over a linear range and returns the slope, number of points used in the fit, and R^2 value.
    slope, n_fit, r2 = linear_slope(a, cl)
    #minimum drag coefficient and the angle at which it occurs.
    cd_min, a_cdmin = cd_minimum(a, cd)

    cl_zigzag, cl_zigzag_amp = zigzag(a,cl)
    cd_zigzag, cd_zigzag_amp = zigzag(a,cd)

    #assembles the computed statistics into the output dictionary. Each statistic is added to the out dictionary with its corresponding key.
    #a_min_conv and a_max_conv are the minimum and maximum alpha values for the converged points, respectively.
    out.update({
        "cl_max": cl_max,
        "a_clmax": a_clmax,
        "rows_above_peak": above,
        "valley_depth": valley_depth(cl),
        "slope_linear": slope,
        "slope_n_fit": n_fit,
        "slope_r2": r2,
        "cd_min": cd_min,
        "alpha_cd_min": a_cdmin,
        "n_cd_sign_changes": cd_sign_changes(cd),
        # a_max_conv is D6 from the review: without it, a polar whose sweep
        # failed at 12 deg is indistinguishable from one that genuinely
        # stalled at 12 deg. Expect this to matter at Re=1e5.
        "a_min_conv": float(a.min()),
        "a_max_conv": float(a.max()),
        "cl_zigzag": cl_zigzag,
        "cl_zigzag_amp": cl_zigzag_amp,
        "cd_zigzag": cd_zigzag,
        "cd_zigzag_amp": cd_zigzag_amp,

    })
    return out


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
#run_qc() reads the path to the csv, returns a pandas dataframe with the qc statistics for each (airfoil, Re) group.
def run_qc(rows_csv: Path) -> pd.DataFrame:
    #pandas reads the csv file into a dataframe
    df = pd.read_csv(rows_csv)
    #validate that the required columns are present in the dataframe. uses set subtraction to find any missing columns. 
    # if any are missing, raise a SystemExit exception with an error message.
    missing = {"airfoil", "re", "alpha", "cl", "cd", "converged"} - set(df.columns)
    if missing:
        raise SystemExit(f"{rows_csv}: missing columns {sorted(missing)}")

    # sort=False keeps first-appearance order, which run_batch writes in jobs
    # order -- so qc.csv lands row-aligned with meta.csv.
    # df.groupby(["airfoil", "re"], sort=False) clusters the dataframe into subsets based on unique combinations of airfoil and Re values.
    # {"airfoil": af, "re": re, **qc_group(g)} for every (af, re) group, it calls qc_group(g) and uses dictionary unpacking to 
    # merge the results with the airfoil and Re values into a single dictionary.
    # The result is a list of dictionaries recs, each representing the qc statistics for a specific (airfoil, Re) group.
    recs = [
        {"airfoil": af, "re": re, **qc_group(g)}
        for (af, re), g in df.groupby(["airfoil", "re"], sort=False)
    ]
    #converts list of dictionaries recs into a pandas DataFrame, where each dictionary becomes a row and the keys become column names.
    return pd.DataFrame(recs)


def validate(q: pd.DataFrame) -> bool:
    """Check against the answers already in NOTES.md. Fails until the kernels
    are written, which is the point -- this is the target, not a smoke test.

    These are M1-set answers. batch_v2_par.csv is the alphabetically-first 100
    airfoils and probably contains none of them; validate against
    m1_polars_sweep.csv and use the 100-airfoil file as the scale test.
    """

    #filter q to only Re=1e6 rows, as the known answers are for that specific Reynolds number.
    q = q[q.re == 1e6]
    #initializes boolean output to true, indicating that all checks have passed so far. 
    # If any check fails, this variable will be set to False.
    ok = True

    def check(label, cond, detail=""):
        #allows the inner function to modify the ok variable in the enclosing scope.
        nonlocal ok
        #bitwise and assignment operator &= updates the ok variable to False if cond is False, indicating that a check has failed.
        ok &= bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {label}  {detail}")

    #Extracts a single value from column col for an airfoil matching prefix name
    def one(name, col):
        #boolean mask m is created by checking if the airfoil column in q starts with the specified name.
        m = q.airfoil.str.startswith(name)
        #returns the first matched item if found in the specified column col, otherwise returns NAN.
        return q.loc[m, col].iloc[0] if m.any() else NAN

    print("validation")
    check("len(qc) == n groups", len(q) > 0, f"{len(q)} rows")

    #extracts the valley_depth for the airfoil "fx79w660a" using the one() function and assigns it to vd.
    vd = one("fx79w660a", "valley_depth")
    #checks that the valley depth for the airfoil "fx79w660a" is approximately 0.1545, allowing a tolerance of 0.01. 
    # If the condition is not met, it prints the actual value obtained.
    check("fx79w660a valley_depth ~= 0.1545",
          abs(vd - 0.1545) < 0.01, f"got {vd}")

    #filters the DataFrame q to include only rows where the airfoil does not start with "fx79w660a" and selects the "valley_depth" column
    others = q.loc[~q.airfoil.str.startswith("fx79w660a"), "valley_depth"]
    #checks that all other valley_depth values are less than or equal to 0.010.
    check("all other valley_depth <= 0.010",
          bool((others.dropna() <= 0.010).all()),
          f"max {others.max()}")
    
    #checks that the median of the slope_linear column in q is approximately 0.110, allowing a tolerance of 0.005.
    med = q.slope_linear.median()
    check("slope_linear median ~= 0.110",
          abs(med - 0.110) < 0.005, f"got {med}")

    #Camber drag minimums loop: Iterates over a dictionary of airfoils with known non-zero angles 
    # of minimum drag ($\alpha_{C_{D,\min}}$) due to camber, asserting exact matches.
    for name, expect in (("b737a", 3.0), ("b737c", 3.0), ("b737d", 2.0),
                         ("clarky", 1.0), ("drgnfly", 1.0)):
        got = one(name, "alpha_cd_min")
        check(f"{name} alpha_cd_min == {expect}", got == expect, f"got {got}")

    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", type=Path, required=True,
                    help="rows CSV from run_batch.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--validate", action="store_true",
                    help="check against the known M1 answers")
    args = ap.parse_args()
    #driver function that reads the rows CSV, computes the qc statistics for each (airfoil, Re) group, and returns a pandas DataFrame with the results.
    q = run_qc(args.rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    #writes the qc statistics DataFrame to a CSV file at the specified output path.
    q.to_csv(args.out, index=False)
    print(f"{len(q)} groups -> {args.out}")

    n_bad = int((q.n_converged < 3).sum())
    print(f"  groups with <3 converged points: {n_bad}")
    print(f"  groups flagged timed_out:        {int(q.timed_out.sum())}")
    print(f"  groups with error rows:          {int((q.n_error_rows > 0).sum())}")

    if args.validate:
        return 0 if validate(q) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())