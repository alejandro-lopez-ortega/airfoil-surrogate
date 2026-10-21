"""Plot anomalous polars by category for manual inspection.

Reads the rows CSV and the qc CSV, selects groups matching each anomaly
category, and writes a multi-page PDF -- one panel per (airfoil, Re), CL and
CD against alpha on twin axes, with the non-converged alphas marked.

The categories are DESCRIPTIVE, not exclusion criteria. The manifest is built
from geometry a priori (build_manifest.py); nothing here removes data. This
script exists so a human can look at the polars behind the odd statistics and
decide what the data card should say about them.

CONTROLS MATTER. Every category is plotted alongside `control` cases at the
same Reynolds number -- well-converged, low-valley, high-R2 groups. At Re=1e5
a third of the population has valley_depth > 0.05, so "looks wrong" is not a
judgement you can make without knowing what normal looks like there.

Requires matplotlib:  uv add matplotlib

Usage:
    uv run scripts/plot_anomalies.py \
        --rows data/processed/m2_polars_v1.csv \
        --qc   data/processed/qc_m2_polars_v1.csv \
        --out  data/processed/anomalies.pdf

    # one category, more cases
    uv run scripts/plot_anomalies.py --category fiction --n 12 ...

    # a specific polar, by name
    uv run scripts/plot_anomalies.py --only s9104BTE.dat --re 3e6 ...
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

SLOPE_WINDOW = (-2.0, 4.0)      # must match qc_polars.py
PANELS_PER_PAGE = 4


# ---------------------------------------------------------------------------
# categories
# ---------------------------------------------------------------------------
# (name, description, mask(qc) -> bool Series, severity column, ascending)
# Severity orders the selection so --n picks the most extreme cases, not an
# arbitrary slice.

CATEGORIES = {
    "truncated_negative": (
        "cl_max < 0 -- converged only over part of the negative-alpha range, "
        "so cl_max is the least-negative point rather than a peak",
        lambda d: d.cl_max < 0,
        "cl_max", True,
    ),
    "negative_slope": (
        "slope_linear < 0 -- lift-curve fit came out negative. Expect these "
        "to be well-converged Re=1e5 polars where the -2..4 window is simply "
        "not linear; slope_r2 is the guard",
        lambda d: d.slope_linear < 0,
        "slope_linear", True,
    ),
    "steep_slope": (
        "slope_linear > 0.20, i.e. ~2x thin-airfoil theory (0.1097). Either a "
        "fit over a non-linear curve or genuine fiction",
        lambda d: d.slope_linear > 0.20,
        "slope_linear", False,
    ),
    "bad_slope_fit": (
        "slope_r2 < 0.50 with the slope itself in a plausible range -- the "
        "number looks fine and means nothing",
        lambda d: (d.slope_r2 < 0.50) & d.slope_linear.between(0.05, 0.20),
        "slope_r2", True,
    ),
    "deep_valley": (
        "largest valley_depth -- CL falls and recovers. At low Re this is "
        "laminar separation bubble behaviour and is REAL; at high Re it is "
        "the mode 3 fiction signature",
        lambda d: d.valley_depth > 0.05,
        "valley_depth", False,
    ),
    "fiction": (
        "absurd on several axes at once -- the fx79w660a signature: deep "
        "valley AND implausible slope AND sparse convergence",
        lambda d: (d.valley_depth > 0.20)
                  & ((d.slope_linear > 0.15) | (d.slope_linear < 0.0)),
        "valley_depth", False,
    ),
    "sparse": (
        "3 to 10 converged points -- every statistic is computed on almost "
        "nothing",
        lambda d: d.n_converged.between(3, 10),
        "n_converged", True,
    ),
    "wandering_cd": (
        "many sign changes in diff(cd). A physical drag polar is unimodal: "
        "one change. Check whether it is bucket noise or a real wander",
        lambda d: d.n_cd_sign_changes >= 8,
        "n_cd_sign_changes", False,
    ),
    "hung": (
        "the sweep timed out -- rows above the hang point are unattempted, "
        "not unconverged",
        lambda d: d.timed_out.astype(bool),
        "n_converged", True,
    ),
    "truncated_peak": (
        "a_clmax == a_max_conv: the CL peak is the last converged point, so "
        "cl_max is a truncation artifact rather than a stall value",
        lambda d: (d.a_clmax == d.a_max_conv) & (d.n_converged > 20),
        "cl_max", False,
    ),
}


def pick_controls(qc: pd.DataFrame, res, n_per_re: int = 1,
                  seed: int = 0) -> pd.DataFrame:
    """Well-behaved groups at the same Re as the anomalies, for comparison."""
    ok = qc[(qc.conv_frac > 0.95) & (qc.valley_depth < 0.01)
            & (qc.slope_r2 > 0.99) & (~qc.timed_out.astype(bool))
            & qc.slope_linear.between(0.09, 0.13)]
    out = [g.sample(min(n_per_re, len(g)), random_state=seed)
           for re, g in ok[ok.re.isin(res)].groupby("re")]
    return pd.concat(out) if out else ok.head(0)


# ---------------------------------------------------------------------------
# plotting
# ---------------------------------------------------------------------------

def plot_one(ax, rows: pd.DataFrame, stat: pd.Series, is_control: bool) -> None:
    """One (airfoil, Re) panel: CL on the left axis, CD on the right (log)."""
    r = rows.sort_values("alpha")
    conv = r[r.converged.astype(bool)]
    fail = r[~r.converged.astype(bool)]

    ax.plot(conv.alpha, conv.cl, "o-", ms=3, lw=1.2, color="#1f77b4", label="CL")
    ax.set_xlabel("alpha (deg)")
    ax.set_ylabel("CL", color="#1f77b4")
    ax.tick_params(axis="y", labelcolor="#1f77b4")
    ax.axhline(0, lw=0.5, color="0.8")
    ax.set_xlim(r.alpha.min() - 1, r.alpha.max() + 1)

    # Non-converged alphas as ticks along the bottom. Often the whole story.
    if len(fail):
        y = ax.get_ylim()[0]
        ax.plot(fail.alpha, np.full(len(fail), y), "|", ms=8,
                color="#d62728", alpha=0.8)

    # The slope fit window, so a bad R2 is visually explicable.
    ax.axvspan(*SLOPE_WINDOW, color="0.9", zorder=0)

    if np.isfinite(stat.get("a_clmax", np.nan)):
        ax.axvline(stat["a_clmax"], lw=0.8, ls="--", color="#2ca02c")

    ax2 = ax.twinx()
    ax2.semilogy(conv.alpha, conv.cd, "s-", ms=2.5, lw=1.0,
                 color="#ff7f0e", alpha=0.85)
    ax2.set_ylabel("CD (log)", color="#ff7f0e")
    ax2.tick_params(axis="y", labelcolor="#ff7f0e")

    tag = "CONTROL  " if is_control else ""
    ax.set_title(
        f"{tag}{stat['airfoil']}   Re={stat['re']:.0e}\n"
        f"conv {int(stat['n_converged'])}/{int(stat['n_rows'])}  "
        f"vd={stat['valley_depth']:.3f}  "
        f"slope={stat['slope_linear']:.4f} (R²={stat['slope_r2']:.3f})\n"
        f"cl_max={stat['cl_max']:.3f}@{stat['a_clmax']:.1f}  "
        f"a_max_conv={stat['a_max_conv']:.1f}  "
        f"cd_sign={int(stat['n_cd_sign_changes'])}"
        + ("  TIMED_OUT" if stat["timed_out"] else ""),
        fontsize=7.5, loc="left",
    )


def plot_category(pdf: PdfPages, name: str, desc: str,
                  sel: pd.DataFrame, rows: pd.DataFrame,
                  controls: pd.DataFrame) -> None:
    """Cover page with the description, then panels, controls last."""
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.08, 0.62, name.replace("_", " ").upper(), fontsize=22)
    fig.text(0.08, 0.50, "\n".join(_wrap(desc, 78)), fontsize=11, va="top")
    fig.text(0.08, 0.30, f"{len(sel)} cases plotted"
             + (f", {len(controls)} controls" if len(controls) else ""),
             fontsize=10, color="0.4")
    pdf.savefig(fig)
    plt.close(fig)

    items = ([(s, False) for _, s in sel.iterrows()]
             + [(s, True) for _, s in controls.iterrows()])

    for i in range(0, len(items), PANELS_PER_PAGE):
        chunk = items[i:i + PANELS_PER_PAGE]
        fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
        for ax, (stat, ctrl) in zip(axes.ravel(), chunk):
            r = rows[(rows.airfoil == stat["airfoil"]) & (rows.re == stat["re"])]
            if len(r):
                plot_one(ax, r, stat, ctrl)
            else:
                ax.text(0.5, 0.5, "no rows found", ha="center")
        for ax in axes.ravel()[len(chunk):]:
            ax.axis("off")
        fig.suptitle(name, fontsize=9, color="0.5")
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        pdf.savefig(fig)
        plt.close(fig)


def _wrap(s: str, w: int) -> list[str]:
    out, line = [], ""
    for word in s.split():
        if len(line) + len(word) + 1 > w:
            out.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    if line:
        out.append(line)
    return out


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", type=Path,
                    default=Path("data/processed/m2_polars_v1.csv"))
    ap.add_argument("--qc", type=Path,
                    default=Path("data/processed/qc_m2_polars_v1.csv"))
    ap.add_argument("--out", type=Path,
                    default=Path("data/processed/anomalies.pdf"))
    ap.add_argument("--category", default="all",
                    choices=["all", *CATEGORIES])
    ap.add_argument("--n", type=int, default=6,
                    help="cases per category, most extreme first")
    ap.add_argument("--controls", type=int, default=2,
                    help="well-behaved comparison panels per category")
    ap.add_argument("--only", default=None,
                    help="plot one airfoil by filename, ignoring categories")
    ap.add_argument("--re", type=float, default=None,
                    help="with --only, restrict to this Reynolds number")
    args = ap.parse_args()

    qc = pd.read_csv(args.qc)
    rows = pd.read_csv(args.rows)
    print(f"{len(qc)} qc groups, {len(rows)} rows")

    args.out.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(args.out) as pdf:
        if args.only:
            sel = qc[qc.airfoil == args.only]
            if args.re is not None:
                sel = sel[np.isclose(sel.re, args.re)]
            if not len(sel):
                raise SystemExit(f"no qc group for {args.only}")
            plot_category(pdf, args.only, "explicit selection", sel, rows,
                          qc.head(0))
            print(f"  {args.only}: {len(sel)} panels")
        else:
            names = list(CATEGORIES) if args.category == "all" else [args.category]
            for name in names:
                desc, mask, sev, asc = CATEGORIES[name]
                hits = qc[mask(qc) & (qc.n_converged >= 3)]
                if not len(hits):
                    print(f"  {name:20s} 0 -- skipped")
                    continue
                sel = hits.sort_values(sev, ascending=asc).head(args.n)
                ctrl = (pick_controls(qc, sel.re.unique(), 1)
                        .head(args.controls) if args.controls else qc.head(0))
                plot_category(pdf, name, desc, sel, rows, ctrl)
                print(f"  {name:20s} {len(hits):5d} matched, "
                      f"{len(sel)} plotted + {len(ctrl)} controls")

    print(f"\n-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())