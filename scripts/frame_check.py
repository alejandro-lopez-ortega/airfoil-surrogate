"""Does the alpha frame matter? stcyr234 -- open since M3 week 1 (NOTES, 14 Sep).

fit_cst.py rotates each section to lay its chord line flat before fitting it;
XFOIL ran each file as drawn (the driver never sends NORM). For most files the
two frames differ by a fraction of a degree. For stcyr234 they differ by
3.67 deg, the most in the corpus.

NeuralFoil was given the rotated shape. So if the difference matters, its cl
polar lines up with XFOIL's only after sliding it about 3.7 deg along alpha;
if it doesn't, the two line up with no slide. This finds the slide that lines
them up best at each Reynolds number, over NeuralFoil's linear range
(alpha -2 to 4 deg).

    uv run scripts/frame_check.py | tee results/m3_frame_check_v2.txt

Reads the NeuralFoil reference and the M2 polars. Writes nothing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

AIRFOIL = "stcyr234"
ROTATION_DEG = 3.67                                  # NOTES, 14 Sep
NEURALFOIL = Path("results/neuralfoil_v1.parquet")
POLARS = Path("data/processed/m2_polars_v1.csv")
SLIDES = np.round(np.arange(-6.0, 6.0001, 0.05), 2)


def stop(msg: str) -> None:
    sys.exit(
        f"\nSTOP: {msg}\n"
        "Nothing is broken: a file or column name differs from what this "
        "script expects. Send this message to Claude."
    )


def stem(s: pd.Series) -> pd.Series:
    return s.astype(str).str.removesuffix(".dat").str.lower()


for path in (NEURALFOIL, POLARS):
    if not path.exists():
        stop(f"{path} not found. Run this from the repo root.")
have = pq.read_schema(NEURALFOIL).names
missing = [c for c in ("airfoil", "re", "alpha", "nf_cl") if c not in have]
if missing:
    stop(f"{NEURALFOIL} has no column(s) {missing}. Its columns are: {have}")

nf = pd.read_parquet(NEURALFOIL, columns=["airfoil", "re", "alpha", "nf_cl"])
nf = nf[stem(nf["airfoil"]) == AIRFOIL]
xf = pd.read_csv(POLARS, usecols=["airfoil", "re", "alpha", "converged", "cl"])
converged = xf["converged"].astype(str).str.lower().isin(["true", "1"])
xf = xf[(stem(xf["airfoil"]) == AIRFOIL) & converged]
if nf.empty:
    stop(f"no rows for {AIRFOIL} in {NEURALFOIL}")
if xf.empty:
    stop(f"no converged rows for {AIRFOIL} in {POLARS}")

print(f"{AIRFOIL}: the two frames differ by {ROTATION_DEG} deg.")
print("slide    = how far NeuralFoil's cl polar must move along alpha to line up with XFOIL's")
print("mismatch = mean |cl difference| over the matched points\n")
print(f"{'Re':>8} {'XFOIL points':>13} {'best slide':>11} "
      f"{'mismatch there':>15} {'mismatch at 0':>14}")

for re_ in sorted(xf["re"].unique()):
    x = xf[np.isclose(xf["re"], re_)].sort_values("alpha")
    n = nf[np.isclose(nf["re"], re_) & nf["alpha"].between(-2, 4)].sort_values("alpha")
    if len(x) < 8 or len(n) < 6:
        print(f"{re_:8.0e} {len(x):13d}   too few converged points; skipped")
        continue
    xa, xc = x["alpha"].to_numpy(), x["cl"].to_numpy()
    na, nc = n["alpha"].to_numpy(), n["nf_cl"].to_numpy()

    def mismatch(slide: float, xa=xa, xc=xc, na=na, nc=nc) -> float:
        a = na + slide
        ok = (a >= xa.min()) & (a <= xa.max())
        if ok.sum() < 6:
            return np.inf
        return float(np.mean(np.abs(np.interp(a[ok], xa, xc) - nc[ok])))

    m = np.array([mismatch(s) for s in SLIDES])
    print(f"{re_:8.0e} {len(x):13d} {SLIDES[m.argmin()]:+10.2f}° "
          f"{m.min():15.4f} {mismatch(0.0):14.4f}")

print(f"""
Reading it:
  best slide near +{ROTATION_DEG} or -{ROTATION_DEG} at most Re: the frame difference
      is real and shows in the numbers. One line in the write-up's limitations,
      with this airfoil as the measured case.
  best slide near 0: it doesn't show; the rotation stays a stated caveat only.
  'mismatch there' should be small, a few hundredths. If it is large,
      NeuralFoil and XFOIL disagree on the polar's shape and the slide means little.""")
