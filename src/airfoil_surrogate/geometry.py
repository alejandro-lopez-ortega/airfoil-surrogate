"""Coordinates -> Kulfan CST-18, the geometry features every model was trained on.

The same code that built the dataset (M3 week 1, Session B), so a .dat file
passed through here gives the same 18 numbers the networks saw in training.
AeroSandbox does the fit: NeuralFoil's inputs come from this exact fitter.
"""

from __future__ import annotations

from pathlib import Path

import aerosandbox as asb
import numpy as np
from aerosandbox.geometry.airfoil.airfoil_families import (
    get_kulfan_coordinates,
    get_kulfan_parameters,
)

from airfoil_surrogate.uiuc_io import load_dat

N_WEIGHTS = 8          # per side -> 8 + 8 + le_weight + te_thickness = 18
N1, N2 = 0.5, 1.0      # conventional airfoil class function; NeuralFoil's values

# --- coordinate loading ------------------------------------------------------
def load_coordinates(path) -> np.ndarray:
    """Nx2 array, Selig order: TE -> upper -> LE -> lower -> TE. path: str or Path."""
    path = Path(path)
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
def fit_cst18(coords: np.ndarray, name: str = "af") -> tuple[dict,dict]:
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

