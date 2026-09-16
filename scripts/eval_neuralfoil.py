"""
NeuralFoil on the same geometry, the same grid, the same inputs.

Session F. Evaluates NeuralFoil over every airfoil x Re x alpha the M2 sweep
requested, from the SAME CST-18 parameters the GBM trains on, so the comparison
is apples-to-apples on inputs.

    uv run scripts/eval_neuralfoil.py --limit 20     # smoke test first
    uv run scripts/eval_neuralfoil.py                # full run

Writes results/neuralfoil_v1.parquet, keyed (airfoil, re, alpha) so it joins
straight onto results/m3_oof_v1.parquet.

WHAT THIS IS NOT
----------------
NeuralFoil is a REFERENCE, not a fair contest, and the write-up must say so:

  - It was trained on XFOIL output, very likely including these same UIUC
    sections. Its "test set" may contain our training data and vice versa.
  - Different XFOIL build, different paneling, its own retry policy. Our labels
    came from PPAR/N=160 on raw file frames with a march-then-cold-retry
    protocol; theirs did not.
  - It is therefore EXPECTED to beat the GBM nearly everywhere. The interesting
    cell is anywhere it does not -- plausibly low Re, where our labels are the
    very thing it approximates.

Settings matched deliberately: n_crit=9 is XFOIL's default and our keystrokes
never set VPAR/N, so both used 9. Our sweeps ran MACH 0 and NeuralFoil is
incompressible, so both are consistent there too.

INHERITED CAVEAT
----------------
The CST parameters were fitted to NORMALIZED coordinates -- normalize() rotates
to align the chord line -- while XFOIL measured alpha in each file's raw frame.
NeuralFoil therefore inherits exactly the same frame mismatch the GBM has: for
the 30 airfoils with |rotation| > 1 deg it is being asked about a section
rotated away from the one that produced the labels. Same handicap for both
models, so the comparison stays fair, but neither is being scored against its
own geometry on those airfoils.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import neuralfoil as nf

GEOMETRY = Path("data/processed/geometry_cst18_v1.csv")
POLARS = Path("data/processed/m2_polars_v1.csv")
OUT = Path("results/neuralfoil_v1.parquet")

N_CRIT = 9
MODEL_SIZE = "large"


def kulfan_params(row: pd.Series) -> dict:
    """Rebuild the parameter dict get_kulfan_parameters returned.

    The CSV flattened it into u0..u7 / l0..l7 / le_weight / te_thickness;
    NeuralFoil wants the original key names back.
    """
    return {
        "upper_weights": row[[f"u{i}" for i in range(8)]].to_numpy(float),
        "lower_weights": row[[f"l{i}" for i in range(8)]].to_numpy(float),
        "leading_edge_weight": float(row["le_weight"]),
        "TE_thickness": float(row["te_thickness"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="only the first N airfoils, for a smoke test")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    geom = pd.read_csv(GEOMETRY)
    if args.limit:
        geom = geom.head(args.limit)

    # The REQUESTED grid, taken from the polars file rather than the dataset:
    # the dataset holds converged rows only, and NeuralFoil should be asked
    # about every alpha XFOIL was asked about -- including the ones it failed.
    # That is what makes analysis_confidence comparable with `converged`.
    polars = pd.read_csv(POLARS, usecols=["re", "alpha"])
    re_ladder = np.sort(polars["re"].unique())
    alphas = np.sort(polars["alpha"].unique())
    print(f"{len(geom)} airfoils x {len(re_ladder)} Re x {len(alphas)} alpha "
          f"= {len(geom) * len(re_ladder) * len(alphas):,} rows")
    print(f"Re: {re_ladder}")
    print(f"alpha: {alphas.min()} to {alphas.max()}, step "
          f"{np.diff(alphas)[0] if len(alphas) > 1 else 'n/a'}\n")

    frames, failures = [], []
    t0 = time.perf_counter()

    for i, (_, row) in enumerate(geom.iterrows()):
        params = kulfan_params(row)
        for re in re_ladder:
            try:
                aero = nf.get_aero_from_kulfan_parameters(
                    params,
                    alpha=alphas,
                    Re=np.full(len(alphas), re),   # explicit, not broadcast
                    n_crit=N_CRIT,
                    model_size=MODEL_SIZE,
                )
            except Exception as e:
                failures.append({"airfoil": row["airfoil"], "re": re, "error": repr(e)})
                continue

            frames.append(pd.DataFrame({
                "airfoil": row["airfoil"],
                "re": re,
                "alpha": alphas,
                "nf_cl": np.asarray(aero["CL"], float),
                "nf_cd": np.asarray(aero["CD"], float),
                "nf_cm": np.asarray(aero["CM"], float),
                "nf_confidence": np.asarray(aero["analysis_confidence"], float),
            }))

        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(geom)}  ({time.perf_counter() - t0:.0f}s)")

    out = pd.concat(frames, ignore_index=True)

    assert not out.duplicated(["airfoil", "re", "alpha"]).any(), "duplicate key"
    assert np.isfinite(out[["nf_cl", "nf_cd", "nf_cm"]].to_numpy()).all(), \
        "non-finite NeuralFoil output"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)

    print(f"\n{time.perf_counter() - t0:.0f}s   wrote {args.out}  ({len(out):,} rows)")
    if failures:
        print(f"{len(failures)} failures:")
        print(pd.DataFrame(failures).head(10).to_string(index=False))

    print("\nsanity, no interpretation:")
    print(out[["nf_cl", "nf_cd", "nf_cm", "nf_confidence"]].describe().to_string())

    n0012 = out.query("airfoil == 'n0012.dat' and re == 1e6 and alpha == 5.0")
    if not n0012.empty:
        print(f"\nn0012 @ Re=1e6, alpha=5: CL {n0012['nf_cl'].iloc[0]:.4f}  "
              f"(Monday's gate gave 0.5580)")


if __name__ == "__main__":
    main()