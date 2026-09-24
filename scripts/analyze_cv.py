"""What the five folds actually say.

Session E, part 2. Reads results/m3_oof_<v>.parquet and writes the tables and
sanity checks that make up the week's deliverable. No training here -- this
reruns in seconds, so iterate on it freely.

    uv run scripts/analyze_cv.py                      # the GBM, as in week 1
    uv run scripts/analyze_cv.py --oof results/m3_oof_mlp_v1.parquet --tag mlp

Writes results/m3_<tag>_<v>.md and figures, <v> being DATA_VERSION from
versions.py. With the defaults and v1 that is results/m3_gbm_v1.md and
results/figs/, byte-for-byte what week 1 wrote; later versions put figures
under results/figs/<v>/. Any
other tag gets its own report and its own results/figs/<tag>/ -- before week 2
both paths were hard-coded, so pointing this at another model's OOF file would
have overwritten the GBM report the week-1 summary cites by commit.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from versions import FIGS, versioned

OOF = versioned("m3_oof", "parquet")

TARGETS = ["cl", "log10_cd", "cm"]

# The data card's own threshold (high-Re 99th percentile), so the bin is
# comparable with anything else keyed to it.
ZIGZAG_THRESHOLD = 0.148

# The QC slope definition. Fit over these alphas and nothing else, or the
# number is not comparable with the card's per-Re figures.
SLOPE_ALPHA_RANGE = (-2.0, 4.0)


# ----------------------------------------------------------------------------
# YOURS
# ----------------------------------------------------------------------------
def lift_curve_slopes(oof: pd.DataFrame) -> pd.DataFrame:
    """Per (airfoil, re), fit dcl/dalpha over SLOPE_ALPHA_RANGE, for BOTH the
    true cl and the predicted cl.

    Return a frame with one row per (airfoil, re) and columns
    [airfoil, re, slope_true, slope_pred].

    This is the sanity check that a row-wise MAE cannot do. MAE asks whether
    each point is close; this asks whether the PREDICTED POLAR has the right
    shape. A model can score well pointwise and still produce a lift curve with
    the wrong slope, which would make it useless for the design work the
    surrogate is for.

    The number to beat is the data card's §7.3: median slope ~0.107-0.111/deg
    at Re >= 1e6, and ~0.125 at 1e5. That low-Re elevation is real -- the
    separation bubble acts as extra camber -- and it is the discriminating
    test. A model that returns 0.11 at 1e5 has learned thin-airfoil theory
    rather than this dataset.

    np.polyfit(x, y, 1)[0] is the slope. Skip any (airfoil, re) with fewer
    than 3 converged rows in the window.
    """
    slopes = []
    #loop over airfoil, re groups
    for (airfoil, re), group in oof.groupby(["airfoil", "re"], observed=True):
        #apply only to the rows within the specified alpha range
        mask = (group["alpha"] >= SLOPE_ALPHA_RANGE[0]) & (group["alpha"] <= SLOPE_ALPHA_RANGE[1])
        group = group[mask]
        #skip groups with fewer than 3 rows after masking
        if len(group) < 3:
            continue
        #true slope and predicted slope within the alpha range (linear)
        slope_true = np.polyfit(group["alpha"], group["cl"], 1)[0]
        #calculate the predicted slope within the alpha range (linear)
        slope_pred = np.polyfit(group["alpha"], group["cl_pred"], 1)[0]
        slopes.append({
            "airfoil": airfoil,
            "re": re,
            "slope_true": slope_true,
            "slope_pred": slope_pred,
        })
    return pd.DataFrame(slopes)


# ----------------------------------------------------------------------------
def err(oof: pd.DataFrame, target: str) -> pd.Series:
    return (oof[f"{target}_pred"] - oof[target]).abs()


def stratified(oof: pd.DataFrame, target: str, tag: str = "gbm") -> dict[str, pd.DataFrame]:
    """MAE by every cut that might matter, for one target."""
    d = oof.assign(e=err(oof, target), floor_e=(oof[f"{target}_floor"] - oof[target]).abs())

    def agg(by):
        g = d.groupby(by, observed=True)
        return pd.DataFrame({
            f"{tag}_mae": g["e"].mean(),
            "floor_mae": g["floor_e"].mean(),
            "ratio": g["floor_e"].mean() / g["e"].mean(),
            "n": g.size(),
        })

    d["zigzag_quintile"] = pd.qcut(d["cl_zigzag"], 5)
    d["oscillating"] = d["cl_zigzag"] > ZIGZAG_THRESHOLD

    return {
        "by Re": agg("re"),
        "by cl_zigzag quintile": agg("zigzag_quintile"),
        f"by oscillating (cl_zigzag > {ZIGZAG_THRESHOLD})": agg("oscillating"),
        "by post_stall": agg("post_stall"),
        "by converged_via": agg("converged_via"),
        "by fold": agg("fold"),
    }


def worst_airfoils(oof: pd.DataFrame, target: str = "cl", n: int = 20) -> pd.DataFrame:
    """The n worst airfoils by mean |error|, with the columns that would
    explain them.

    Two competing predictions are on the table, from NOTES.md:
      Mon -- rotation cases (Goettingen, Eiffel, early-1920s sections) at HIGH
             Re on smooth polars, because norm_rotation_deg means the CST
             geometry and the alpha label disagree by up to 3.67 deg.
      Tue -- low-Re oscillators, because the cl_zigzag gradient is monotone and
             the Re gradient runs the same way.
    Both could be true. They live in different cells, so look at re_worst and
    cl_zigzag together rather than at the names alone.
    """
    d = oof.assign(e=err(oof, target))
    g = d.groupby("airfoil")
    out = pd.DataFrame({
        "mae": g["e"].mean(),
        "cl_zigzag": g["cl_zigzag"].mean(),
        "rotation_deg": g["norm_rotation_deg"].first().abs(),
        "fit_max_dy": g["fit_max_dy"].first(),
        "post_stall_frac": g["post_stall"].mean(),
    })
    # Which Re carries the error for this airfoil -- the discriminating column.
    out["re_worst"] = d.loc[d.groupby("airfoil")["e"].idxmax(), ["airfoil", "re"]] \
                       .set_index("airfoil")["re"]
    return out.nlargest(n, "mae")


def polar_figures(oof: pd.DataFrame, airfoils: list[str], tag: str = "gbm") -> None:
    """cd polars, truth vs prediction, all 5 Re. Should be U-shaped with the
    floor falling as Re rises."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs = FIGS if tag == "gbm" else FIGS / tag
    figs.mkdir(parents=True, exist_ok=True)
    for name in airfoils:
        sub = oof[oof["airfoil"] == name]
        if sub.empty:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for re, grp in sub.groupby("re"):
            grp = grp.sort_values("alpha")
            axes[0].plot(grp["alpha"], grp["cl"], "-", lw=1)
            axes[0].plot(grp["alpha"], grp["cl_pred"], "--", lw=1)
            axes[1].semilogy(grp["alpha"], 10**grp["log10_cd"], "-", lw=1,
                             label=f"Re={re:.0e}")
            axes[1].semilogy(grp["alpha"], 10**grp["log10_cd_pred"], "--", lw=1)
        axes[0].set(xlabel="alpha (deg)", ylabel="cl", title=f"{name}  (solid=XFOIL, dashed={tag.upper()})")
        axes[1].set(xlabel="alpha (deg)", ylabel="cd")
        axes[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(figs / f"polar_{name.removesuffix('.dat')}.png", dpi=120)
        plt.close(fig)


def git_hash() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", type=Path, default=OOF,
                    help="any OOF file written by run_cv.py; the schema is model-independent")
    ap.add_argument("--tag", default="gbm",
                    help="names the report, the figure directory and the MAE column")
    args = ap.parse_args()
    tag = args.tag

    #loads the out of fold (OOF) predictions dataframe
    oof = pd.read_parquet(args.oof)
    #initialize a list called lines to accumulate Mardown text for the final report
    lines = [f"# M3 {tag.upper()}, 5-fold out-of-fold\n",
             f"- commit: `{git_hash()}`",
             f"- folds: `configs/m3_folds_v1.csv`",
             f"- rows: {len(oof):,}, airfoils: {oof['airfoil'].nunique()}\n"]

    # Headline, with cd in original units alongside the log the model optimised.
    head = []
    #iterates over each target variable to compute headline statistics
    for target in TARGETS:
        head.append({"target": target,
                     f"{tag}_mae": err(oof, target).mean(), #call helper function to compute absolute errors (|predicted - true|)
                     "floor_mae": (oof[f"{target}_floor"] - oof[target]).abs().mean()}) #compute mean absolute error for the floor baseline
    cd_err = (10**oof["log10_cd_pred"] - 10**oof["log10_cd"]).abs() #computes additional metrics for cd based on its original units
    cd_floor = (10**oof["log10_cd_floor"] - 10**oof["log10_cd"]).abs()
    #appends these results into the headline statistics dataframe
    head.append({"target": "cd (original units)",
                 f"{tag}_mae": cd_err.mean(), "floor_mae": cd_floor.mean()})
    #asembles into a pandas dataframe 
    head = pd.DataFrame(head).assign(ratio=lambda d: d["floor_mae"] / d[f"{tag}_mae"])
    #print the headline statistics to the console and append them to the Markdown report
    print(head.to_string(index=False))
    lines += ["## Headline\n", head.to_markdown(index=False), ""]
    #startified analysis across different subsets of the data
    #for each target, generate stratified error tables and append them to the report
    for target in TARGETS:
        lines.append(f"\n## {target}\n")
        #stratified is a helper function that breaks down MAE performance by subset (re, zigzag_quantile,etc)
        for name, table in stratified(oof, target, tag).items():
            print(f"\n{target} — {name}\n{table.to_string()}")
            lines += [f"### {name}\n", table.to_markdown(), ""]

    #analyze lift-curve slopes by computing the median slope for each Reynolds number and the associated error
    slopes = lift_curve_slopes(oof)
    # groups the slopes by Reynolds number, takes the median, 
    # calculates the error between predicted and true slopes, p
    # rints the summary, and adds it to the report lines.
    by_re = slopes.groupby("re")[["slope_true", "slope_pred"]].median()
    by_re["error"] = by_re["slope_pred"] - by_re["slope_true"]
    print(f"\nlift-curve slope, median by Re (fit over {SLOPE_ALPHA_RANGE} deg)\n"
          f"{by_re.to_string()}")
    lines += ["\n## Lift-curve slope, median by Re\n",
              f"Fitted over alpha in {SLOPE_ALPHA_RANGE}, the QC definition.\n",
              by_re.to_markdown(), ""]

    #worst airfoils finds the 20 airfoils with the highest cl MAE
    worst = worst_airfoils(oof)
    print(f"\n20 worst airfoils by cl MAE\n{worst.to_string()}")
    lines += ["\n## 20 worst airfoils, cl\n", worst.to_markdown(), ""]

    #creates plots for the worst 3 performing profiles + NACA0012
    polar_figures(oof, worst.index[:3].tolist() + ["n0012.dat"], tag)

    report = versioned(f"m3_{tag}", "md")
    report.write_text("\n".join(lines))
    print(f"\nwrote {report} and {FIGS if tag == 'gbm' else FIGS / tag}/")


if __name__ == "__main__":
    main()