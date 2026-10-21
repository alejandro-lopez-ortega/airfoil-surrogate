"""Airfoil geometry audit"
Takes raw `AirfoilFile` objects from `uiuc_io` and applies domain checks:
1. Multi-element: detect how many times contour returns to x>=0.99
2. Check chord normalization
3. Check ordering x=1 -> 0 ->1
4. Point count
5. Thickness and camber (and location)
6. Leading edge and where it falls in element count
7. Duplicate consecutive points
8. T/F name
9. Blunt trailing edge
10. Point coverage: the largest chord-wise gap between consecutive points
11. Where the gap sits: at the trailing edge, in the interior, at the leading edge
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

#Import AirfoilFile
from airfoil_surrogate.uiuc_io import AirfoilFile, iter_dat_files, load_dat


def _count_elements(x, y):
    if len(x) < 3:
        return 0
    step = np.hypot(np.diff(x), np.diff(y))
    med = np.median(step[step > 0])
    jumps = np.sum(step > max(0.05, 10 * med))
    return int(jumps) + 1

def _detect_multi_element_count(x: np.ndarray, threshold: float = 0.99) -> int:
    """Detect multi-element airfoils by counting passes to x >= threshold."""
    if len(x) == 0:
        return 0
    at_te = x >= threshold
    # Count transitions from False to True (entering a TE region)
    returns_to_te = np.sum(~at_te[:-1] & at_te[1:])
    # Add 1 if the profile starts at TE
    if at_te[0]:
        returns_to_te += 1
    return int(returns_to_te)


def _compute_thickness_and_camber(
    x: np.ndarray, y: np.ndarray, le_idx: int
) -> tuple[float, float, float, float]:
    """Interpolate upper and lower surfaces to calculate thickness and camber metrics.

    Returns: (max_thickness, x_max_thickness, max_camber, x_max_camber)
    """
    if len(x) < 4 or le_idx in (0, len(x) - 1):
        return np.nan, np.nan, np.nan, np.nan

    # Split into upper (0 -> LE) and lower (LE -> end) segments
    x_upper, y_upper = x[: le_idx + 1], y[: le_idx + 1]
    x_lower, y_lower = x[le_idx:], y[le_idx:]

    # Ensure monotonic increasing x for np.interp
    if x_upper[0] > x_upper[-1]:
        x_upper, y_upper = x_upper[::-1], y_upper[::-1]
    if x_lower[0] > x_lower[-1]:
        x_lower, y_lower = x_lower[::-1], y_lower[::-1]

    # Shared evaluation grid between common x overlap
    x_start = max(float(np.min(x_upper)), float(np.min(x_lower)), 0.0)
    x_end = min(float(np.max(x_upper)), float(np.max(x_lower)), 1.0)

    if x_end <= x_start:
        return np.nan, np.nan, np.nan, np.nan

    x_grid = np.linspace(x_start, x_end, 200)

    # Remove duplicates before interpolation to avoid zero division
    u_idx = np.unique(x_upper, return_index=True)[1]
    l_idx = np.unique(x_lower, return_index=True)[1]

    y_u_interp = np.interp(x_grid, x_upper[u_idx], y_upper[u_idx])
    y_l_interp = np.interp(x_grid, x_lower[l_idx], y_lower[l_idx])

    # Thickness and Camber curves
    t_curve = y_u_interp - y_l_interp
    c_curve = 0.5 * (y_u_interp + y_l_interp)

    t_max_idx = np.argmax(t_curve)
    c_max_idx = np.argmax(np.abs(c_curve))

    return (
        float(t_curve[t_max_idx]),
        float(x_grid[t_max_idx]),
        float(c_curve[c_max_idx]),
        float(x_grid[c_max_idx]),
    )


def _surface_gaps(x: np.ndarray, le_idx: int) -> tuple[float, float, float, float]:
    """Largest chord-wise gap between consecutive points on each surface.

    Returns (gap_upper, x_gap_upper, gap_lower, x_gap_lower): each gap as a
    fraction of the file's x-extent, and the x at which it starts. NaN when the
    file has no interior leading edge to split at -- the ordering screens deal
    with those files, and a NaN here decides nothing (build_manifest.py's
    fillna(False)).
    """
    n = len(x)
    if n < 4 or not (0 < le_idx < n - 1):
        return (np.nan,) * 4
    span = float(np.max(x) - np.min(x))
    if span <= 0:
        return (np.nan,) * 4
    out: list[float] = []
    for s in (x[: le_idx + 1][::-1], x[le_idx:]):        # both run LE -> TE
        dx = np.abs(np.diff(s))
        k = int(np.argmax(dx))
        out += [float(dx[k] / span), float(min(s[k], s[k + 1]))]
    return tuple(out)


def _gap_parts(s: np.ndarray, span: float) -> tuple[float, float, float]:
    """(le_gap, interior_gap, terminal_gap) for one surface's x-stations, each
    as a fraction of the file's x-extent.

    WHY THE SPLIT (24 Sep). CST's class function x**0.5 * (1 - x) is ZERO at the
    trailing edge, so the TE point is satisfied whatever the weights are: it
    carries no information about the shape. A gap that runs from the last real
    point to the TE is therefore polynomial EXTRAPOLATION; a gap with points on
    both sides is interpolation. Planted on complete files, the terminal kind
    invents ~10x more at every size (0.40: up to 1.08 of chord terminal vs 0.068
    interior; b707b's actual hump is 1.054). x**0.5 is zero at the LE too, so the
    same holds there in principle -- recorded, though every file is dense there.

    Points within 0.1% of chord of either end are treated as AT that end, so a
    file with two points stacked at the TE (blunt edges, duplicated closures)
    still reports its real terminal gap rather than zero.
    """
    eps = 1e-3 * span
    x_le, x_te = float(np.min(s)), float(np.max(s))
    inner = np.sort(s[(s > x_le + eps) & (s < x_te - eps)])
    if len(inner) == 0:
        return (np.nan,) * 3
    le = (inner[0] - x_le) / span
    te = (x_te - inner[-1]) / span
    it = float(np.max(np.diff(inner))) / span if len(inner) > 1 else 0.0
    return float(le), it, float(te)


def audit_single_file(af: AirfoilFile) -> dict[str, Any]:
    """Run all 9 domain checks on a single raw AirfoilFile."""
    xy = af.xy.copy()

    # Pre-check: Handle/strip Lednicer header in xy[0] if present
    # so header numbers (e.g. "61. 61.") don't pollute coordinate bounds
    header_stripped = False
    if len(xy) > 0 and af.first_line_numeric:
        if xy[0, 0] > 1.5 or xy[0, 1] > 1.5:
            xy = xy[1:]
            header_stripped = True

    x = xy[:, 0] if len(xy) > 0 else np.array([])
    y = xy[:, 1] if len(xy) > 0 else np.array([])
    N = len(xy)

    # 1. Multi-element detection
    n_elements = _count_elements(x, y)
    is_multi_element = n_elements > 1

    # 2. Chord normalization
    x_min = float(np.min(x)) if N > 0 else np.nan
    x_max = float(np.max(x)) if N > 0 else np.nan
    is_normalized = bool(abs(x_min - 0.0) <= 0.02 and abs(x_max - 1.0) <= 0.02)

    # 3. Check ordering (Selig format: TE(1) -> LE(0) -> TE(1))
    le_idx = int(np.argmin(x)) if N > 0 else -1
    starts_near_te = bool(N > 0 and x[0] >= 0.8)
    ends_near_te = bool(N > 0 and x[-1] >= 0.8)
    le_in_middle = bool(0 < le_idx < N - 1)
    is_selig_ordered = starts_near_te and ends_near_te and le_in_middle

    # 4. Point count
    point_count = af.n_points

    # 5. Thickness and Camber (plus locations)
    max_t, x_max_t, max_c, x_max_c = _compute_thickness_and_camber(x, y, le_idx)

    # 6. Leading edge details
    le_x = float(x[le_idx]) if N > 0 else np.nan
    le_y = float(y[le_idx]) if N > 0 else np.nan
    le_relative_pos = float(le_idx / (N - 1)) if N > 1 else np.nan

    # 7. Duplicate consecutive points
    if N > 1:
        dupes = np.hypot(np.diff(x), np.diff(y)) < 1e-8
        n_duplicates = int(np.sum(dupes))
    else:
        n_duplicates = 0

    # 8. Has Name (T/F)
    has_name = af.name is not None and len(af.name.strip()) > 0
    name_starts_tf = bool(af.name) and af.name.strip()[0].upper() in ("T", "F")

    

        # 9. Trailing edge. MEASUREMENTS -- always recorded. The thresholds below
    #    are judgments and are reproducible from these three numbers.
    #    Recording te_gap only when it already exceeded 0.005 made the column
    #    circular: the distribution's minimum was the cut, not the corpus.
    if N >= 2:
        te_dx = float(abs(x[0] - x[-1]))
        te_dy = float(abs(y[0] - y[-1]))
        te_gap = float(np.hypot(x[0] - x[-1], y[0] - y[-1]))
    else:
        te_dx = te_dy = te_gap = np.nan

    is_open_contour = bool(te_dx > 0.05)
    is_blunt_te = bool(te_dx <= 0.05 and te_dy > 0.005)

    # 10. Point coverage. MEASUREMENT -- recorded for every file, no threshold
    #     here; build_manifest.py holds the cut. Inside a gap nothing constrains
    #     a curve through the points: not the CST fit (fit_max_dy is measured
    #     only AT the points) and not XFOIL's spline. Nor can max_thickness above
    #     see one -- it interpolates straight across. Added 23 Sep: b707b has no
    #     points between 60% chord and the TE on either surface (gap 0.40),
    #     b707c none aft of 70% (0.30), and both fits invented the rest.
    gap_up, x_gap_up, gap_lo, x_gap_lo = _surface_gaps(x, le_idx)
    max_gap = float(np.nanmax([gap_up, gap_lo])) if np.isfinite([gap_up, gap_lo]).any() else np.nan

    # 11. The same gaps, split by WHERE they sit -- see _gap_parts. The screens
    #     in build_manifest.py read term_gap and int_gap; le_gap is recorded so
    #     the leading edge stays checked.
    le_u = it_u = te_u = le_l = it_l = te_l = np.nan
    span = float(np.max(x) - np.min(x)) if N > 0 else 0.0
    if N >= 4 and 0 < le_idx < N - 1 and span > 0:
        le_u, it_u, te_u = _gap_parts(x[: le_idx + 1], span)
        le_l, it_l, te_l = _gap_parts(x[le_idx:], span)
    _mx = lambda a, b: float(np.nanmax([a, b])) if np.isfinite([a, b]).any() else np.nan  # noqa: E731
    term_gap, int_gap, le_gap = _mx(te_u, te_l), _mx(it_u, it_l), _mx(le_u, le_l)

    return {
        "filename": af.path.name,
        "has_name": has_name,
        "start_with_TF": name_starts_tf,
        "airfoil_name": af.name or "",
        "point_count": point_count,
        "n_elements": n_elements,
        "is_multi_element": is_multi_element,
        "is_open_contour": is_open_contour,
        "is_normalized": is_normalized,
        "x_min": x_min,
        "x_max": x_max,
        "is_selig_ordered": is_selig_ordered,
        "le_index": le_idx,
        "le_relative_pos": round(le_relative_pos, 4) if not np.isnan(le_relative_pos) else np.nan,
        "le_x": le_x,
        "le_y": le_y,
        "max_thickness": round(max_t, 5) if not np.isnan(max_t) else np.nan,
        "x_max_thickness": round(x_max_t, 4) if not np.isnan(x_max_t) else np.nan,
        "max_camber": round(max_c, 5) if not np.isnan(max_c) else np.nan,
        "x_max_camber": round(x_max_c, 4) if not np.isnan(x_max_c) else np.nan,
        "n_duplicate_points": n_duplicates,
        "te_gap": round(te_gap, 6) if not np.isnan(te_gap) else np.nan,
        "te_dx": round(te_dx, 6) if not np.isnan(te_dx) else np.nan,
        "te_dy": round(te_dy, 6) if not np.isnan(te_dy) else np.nan,
        "is_blunt_te": is_blunt_te,
        "max_gap": round(max_gap, 5) if not np.isnan(max_gap) else np.nan,
        "max_gap_upper": round(gap_up, 5) if not np.isnan(gap_up) else np.nan,
        "x_gap_upper": round(x_gap_up, 4) if not np.isnan(x_gap_up) else np.nan,
        "max_gap_lower": round(gap_lo, 5) if not np.isnan(gap_lo) else np.nan,
        "x_gap_lower": round(x_gap_lo, 4) if not np.isnan(x_gap_lo) else np.nan,
        "term_gap": round(term_gap, 5) if not np.isnan(term_gap) else np.nan,
        "term_gap_upper": round(te_u, 5) if not np.isnan(te_u) else np.nan,
        "term_gap_lower": round(te_l, 5) if not np.isnan(te_l) else np.nan,
        "int_gap": round(int_gap, 5) if not np.isnan(int_gap) else np.nan,
        "int_gap_upper": round(it_u, 5) if not np.isnan(it_u) else np.nan,
        "int_gap_lower": round(it_l, 5) if not np.isnan(it_l) else np.nan,
        "le_gap": round(le_gap, 5) if not np.isnan(le_gap) else np.nan,
        "first_line_numeric": af.first_line_numeric,
        "header_stripped": header_stripped,
        "encoding": af.encoding,
        "had_crlf": af.had_crlf,
        "n_unparseable_lines": af.n_unparseable,
    }


def run_batch_audit(
    input_dir: str | Path, output_csv: str | Path = "~/airfoil-surrogate/data/processed/uiuc_audit.csv"
) -> Path:
    """Run batch audit over all .dat files in input_dir and export CSV."""
    input_path = Path(input_dir).expanduser()
    output_path = Path(output_csv).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dat_files = iter_dat_files(input_path)
    print(f"Found {len(dat_files)} files in {input_path}")

    records = []
    for filepath in dat_files:
        af = load_dat(filepath)
        record = audit_single_file(af)
        records.append(record)

    if records:
        fieldnames = list(records[0].keys())
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)

    print(f"Audit completed successfully! Saved results to {output_path}")
    return output_path


if __name__ == "__main__":
    import sys

    raw_directory = sys.argv[1] if len(sys.argv) > 1 else "~/airfoil-surrogate/data/raw/uiuc"
    run_batch_audit(raw_directory)

