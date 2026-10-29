"""
Fit Kulfan/CST-18 parameters to every airfoil in the M2 manifest.

Session B, M3 week 1. Output feeds build_dataset.py as the geometry features.

    uv run scripts/fit_cst.py --gates          # NACA 0012 checks only, ~2 s
    uv run scripts/fit_cst.py                  # full manifest -> CSV

Columns out: airfoil, u0..u7, l0..l7, le_weight, te_thickness,
             fit_max_dy, fit_rms_dy, norm_rotation_deg, norm_scale, norm_dx, norm_dy

The last four are normalization diagnostics, not features. See NOTE 2.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from airfoil_surrogate.geometry import N_WEIGHTS, fit_cst18, load_coordinates

fit_one = fit_cst18     # the name every M3 note uses

GATE_AIRFOIL = "n0012"  # NACA 0012, for gates. Symmetric, so le_weight ~ 0, te_thickness ~ 0.12``

# --- paths: adjust to your repo ---------------------------------------------
MANIFEST = Path("configs/airfoils_m2.txt")
RAW_DIR = Path("data/raw/uiuc")
OUT = Path("data/processed/geometry_cst18_v1.csv")



# --- gates -------------------------------------------------------------------
def run_gates() -> None:
    coords = load_coordinates(RAW_DIR / (GATE_AIRFOIL + ".dat"))
    row, params = fit_one(coords, GATE_AIRFOIL)
    #upper is the upper weights, lower is the lower weights, both arrays of length N_WEIGHTS
    upper = np.array([row[f"u{i}"] for i in range(N_WEIGHTS)])
    lower = np.array([row[f"l{i}"] for i in range(N_WEIGHTS)])
    print(f"symmetry   max|upper + lower| = {np.max(np.abs(upper + lower)):.2e}   (want < 1e-3)")
    print(f"le_weight  {row['le_weight']:+.2e}                    (want ~0)")
    print(f"te_thick   {row['te_thickness']:.5f}   vs file TE gap — compare by hand")
    print(f"fit_max_dy {row['fit_max_dy']:.2e}")

    # The gate that matters: do these parameters mean what NeuralFoil thinks?
    import neuralfoil as nf
    #calls the NeuralFoil function to get the aerodynamic coefficients from the fitted Kulfan 
    # parameters at alpha=5.0, Re=1e6, n_crit=9, and model_size="large"
    aero = nf.get_aero_from_kulfan_parameters(
        params, alpha=5.0, Re=1e6, n_crit=9, model_size="large"
    )
    # The NeuralFoil CL should be close to the XFOIL CL of 0.5580 at the same conditions
    cl = float(np.atleast_1d(aero["CL"])[0])
    print(f"\nNeuralFoil CL = {cl:.4f}   vs your XFOIL 0.5580   (want |d| < 0.02)")

    for a in (0.0, 5.0, 10.0):
        print(a, float(np.atleast_1d(nf.get_aero_from_kulfan_parameters(
            params, alpha=a, Re=1e6, n_crit=9, model_size="large")["CL"])[0]))


# --- main --------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gates", action="store_true", help="NACA 0012 checks, then exit")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    #gate case for N0012.dat, NACA 0012 checks, then exit
    if args.gates:
        run_gates()
        return
    #manifest is a list of airfoil names, one per line, in the raw directory, MANIFEST= configs/airfoils_m2.txt
    #names is the list of airfoil names, stripped of whitespace and empty lines
    raw = [
        n.strip() for n in MANIFEST.read_text().splitlines()
        if n.strip() and not n.lstrip().startswith("#")
    ]   
    stems = [n.removesuffix(".dat") for n in raw]        # for building paths
    files = [f"{s}.dat" for s in stems]                  # for the audit index
    print(f"{len(stems)} airfoils, e.g. {stems[:3]}")
    #audit is a pandas dataframe containing the audit results for the airfoils, read from the CSV file "data/processed/uiuc_audit.csv"
    audit = pd.read_csv("data/processed/uiuc_audit.csv").set_index("filename")
    #audit_m2 is a subset of the audit dataframe, containing only the rows corresponding to the airfoils in the names list, 
    # with the index set to the airfoil filenames
    audit_m2 = audit.loc[files]
    #bad is a list of airfoil names that are not Selig-ordered, obtained by filtering the audit_m2 dataframe 
    # for rows where the "is_selig_ordered" column is False
    bad = audit_m2.index[~audit_m2["is_selig_ordered"]].tolist()
    #assert tests that there are no bad airfoils, raising an AssertionError with a message if any are found
    assert not bad, f"not Selig-ordered: {bad}"

    t0 = time.perf_counter()
    rows, failures = [], []
    #loop over each airfoil name, load its coordinates, fit the Kulfan/CST-18 parameters, and record the results or failures
    for stem in stems:
        try:
            row, _ = fit_one(load_coordinates(RAW_DIR / f"{stem}.dat"), stem)
            rows.append(row)
        except Exception as e:
            failures.append({"airfoil": stem, "error": repr(e)})

    if not rows:
        print(pd.DataFrame(failures).head(10).to_string(index=False))
        raise SystemExit(f"all {len(failures)} failed")

    #start a panda dataframe with the rows, 
    df = pd.DataFrame(rows)
    #polar_keys is a set of unique airfoil names from the CSV file "data/processed/m2_polars_v1.csv"
    # , which contains aerodynamic polar data for the airfoils
    polar_keys = set(
        pd.read_csv("data/processed/m2_polars_v1.csv", usecols=["airfoil"])["airfoil"].unique()
    )
    #missing compares the polar_keys set with the airfoil names in the dataframe df, 
    # and extra compares the airfoil names in df with the polar_keys set
    missing = polar_keys - set(df["airfoil"])
    extra = set(df["airfoil"]) - polar_keys
    #assert checks that there are no missing or extra airfoils, raising an AssertionError with a message if any are found
    assert not missing and not extra, f"{len(missing)} polars without geometry, {len(extra)} unmatched"

    #create the output directory if it doesn't exist, save the dataframe to a CSV file
    args.out.parent.mkdir(parents=True, exist_ok=True)
    #convert to csv and save to the specified output path, print summary of results
    df.to_csv(args.out, index=False)
    print(f"{len(df)} fitted, {len(failures)} failed, {time.perf_counter() - t0:.1f} s")

    if failures:
        print(pd.DataFrame(failures).to_string(index=False))

    print("\nfit_max_dy quantiles:")
    print(df["fit_max_dy"].quantile([0.5, 0.9, 0.99, 1.0]).to_string())
    print("\n10 worst:")
    print(df.nlargest(10, "fit_max_dy")[
        ["airfoil", "fit_max_dy", "te_thickness", "norm_rotation_deg"]
    ].to_string(index=False))
    print(df.nlargest(10, "norm_rotation_deg")[
        ["airfoil", "fit_max_dy", "te_thickness", "norm_rotation_deg"]
    ].to_string(index=False))

if __name__ == "__main__":
    main()