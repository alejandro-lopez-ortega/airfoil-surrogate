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
from curses import raw
from sys import audit
import time
from pathlib import Path
from tkinter.font import names

import numpy as np
import pandas as pd

import aerosandbox as asb
from airfoil_surrogate.uiuc_io import load_dat
from aerosandbox.geometry.airfoil.airfoil_families import (
    get_kulfan_parameters,
    get_kulfan_coordinates,
)

N_WEIGHTS = 8          # per side -> 8 + 8 + le_weight + te_thickness = 18
N1, N2 = 0.5, 1.0      # conventional airfoil class function; NeuralFoil's values
GATE_AIRFOIL = "n0012"  # NACA 0012, for gates. Symmetric, so le_weight ~ 0, te_thickness ~ 0.12``

# --- paths: adjust to your repo ---------------------------------------------
MANIFEST = Path("configs/airfoils_m2.txt")
RAW_DIR = Path("data/raw/uiuc")
OUT = Path("data/processed/geometry_cst18_v1.csv")


# --- coordinate loading ------------------------------------------------------
def load_coordinates(path: Path) -> np.ndarray:
    """Nx2 array, Selig order: TE -> upper -> LE -> lower -> TE."""
    af = load_dat(path)
    xy = af.xy.copy()
    # uiuc_io keeps a numeric first line as a coordinate on purpose and flags it;
    # deciding it's a Lednicer count header is the audit layer's call. Same rule
    # as audit_single_file, so both layers see the same geometry.
    if len(xy) and af.first_line_numeric and (xy[0, 0] > 1.5 or xy[0, 1] > 1.5):
        xy = xy[1:]
    if len(xy) < 4:
        raise ValueError(f"{path.name}: {len(xy)} points after header strip")
    return xy


# --- residual ----------------------------------------------------------------
def surface_split(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split Selig coordinates into (upper, lower), each x-increasing."""
    le = int(np.argmin(coords[:, 0]))
    upper = coords[: le + 1][::-1]   # reverse -> x increasing from LE
    lower = coords[le:]              # already x increasing
    return upper, lower


def fit_residual(original: np.ndarray, reconstructed: np.ndarray) -> tuple[float, float]:
    """max and RMS |dy|/c between the original and the CST reconstruction.

    The reconstruction lives on a cosine-spaced grid, so it is interpolated onto
    the original's own x-stations rather than compared index-to-index.
    """
    dys = []
    #loop over the upper and lower surfaces of the original and reconstructed coordinates, 
    # interpolate the reconstructed surface onto the original x-coordinates, and compute the vertical deviation
    #zip pairs the upper and lower surfaces of the original and reconstructed coordinates together
    for orig_s, recon_s in zip(surface_split(original), surface_split(reconstructed)):
        xo, yo = orig_s[:, 0], orig_s[:, 1]
        xr, yr = recon_s[:, 0], recon_s[:, 1]
        order = np.argsort(xr)       # np.interp requires increasing x
        #computes error between the original and reconstructed surfaces by interpolating the reconstructed surface 
        # onto the original x-coordinates and calculating the difference in y-coordinates
        dys.append(yo - np.interp(xo, xr[order], yr[order]))
    dy = np.concatenate(dys)
    return float(np.max(np.abs(dy))), float(np.sqrt(np.mean(dy**2)))


# --- the fit -----------------------------------------------------------------
def fit_one(coords: np.ndarray, name: str = "af") -> dict:
    # Normalize explicitly so the transform is visible and recordable — see NOTE 2.
    # aerosandbox's normalize() returns a dict with the transform parameters, which we record.
    norm = asb.Airfoil(name=name, coordinates=coords).normalize(return_dict=True)
    #coords_n is the normalized coordinates of the airfoil, after applying the normalization transform
    coords_n = norm["airfoil"].coordinates

    # Guard: C = x**0.5 is NaN for x < 0, and rounding can put a station at -1e-16.
    coords_n[:, 0] = np.clip(coords_n[:, 0], 0.0, 1.0)
    #get_kulfan_parameters fits the Kulfan/CST-18 parameters to the normalized coordinates, returning a dict of parameters
    params = get_kulfan_parameters(
        coordinates=coords_n,
        n_weights_per_side=N_WEIGHTS,
        N1=N1,
        N2=N2,
        normalize_coordinates=False,   # already done, above
        method="least_squares",        # default; ~20x faster than "opti"
    )
    #get_kulfan_coordinates reconstructs the coordinates from the fitted Kulfan/CST-18 parameters, returning the reconstructed coordinates
    recon = get_kulfan_coordinates(**params)  # keys match kwargs exactly
    #fit_residual computes the maximum and RMS vertical deviation between the original normalized coordinates 
    # and the reconstructed coordinates, returning max_dy and rms_dy
    max_dy, rms_dy = fit_residual(coords_n, recon)

    # row output: airfoil, u0..u7, l0..l7, le_weight, te_thickness, fit_max_dy, fit_rms_dy,
    #             norm_rotation_deg, norm_scale, norm_dx, norm_dy
    row = {"airfoil": f"{name}.dat"}
    row.update({f"u{i}": float(w) for i, w in enumerate(params["upper_weights"])})
    row.update({f"l{i}": float(w) for i, w in enumerate(params["lower_weights"])})
    row["le_weight"] = float(params["leading_edge_weight"])
    row["te_thickness"] = float(params["TE_thickness"])
    row["fit_max_dy"] = max_dy
    row["fit_rms_dy"] = rms_dy
    row["norm_rotation_deg"] = float(norm["rotation_angle"])
    row["norm_scale"] = float(norm["scale_factor"])
    row["norm_dx"] = float(norm["x_translation"])
    row["norm_dy"] = float(norm["y_translation"])
    return row, params


# --- gates -------------------------------------------------------------------
def run_gates() -> None:
    coords = load_coordinates(RAW_DIR / (GATE_AIRFOIL + ".dat"))
    row, params = fit_one(coords, GATE_AIRFOIL)
    #u is the upper weights, l is the lower weights, both arrays of length N_WEIGHTS
    u = np.array([row[f"u{i}"] for i in range(N_WEIGHTS)])
    l = np.array([row[f"l{i}"] for i in range(N_WEIGHTS)])
    print(f"symmetry   max|u + l| = {np.max(np.abs(u + l)):.2e}   (want < 1e-3)")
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