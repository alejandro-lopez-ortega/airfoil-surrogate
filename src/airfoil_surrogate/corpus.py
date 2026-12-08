"""The training airfoils' shapes, for one question: which is closest to a new shape?

The served networks were trained on every airfoil with converged rows in the
data version they record (data v2: 1,609 airfoils). Their 18 CST parameters ship
with the package in data/corpus_shapes_<version>.csv, written once by
scripts/export_corpus_shapes.py and committed.

Shapes are rebuilt from the parameters exactly as aerosandbox's
get_kulfan_coordinates does (Bernstein weights times the class function, plus
the leading-edge term on both surfaces, plus half the trailing-edge thickness
times x on each), on a fixed cosine-spaced chord grid. A test checks the two
agree.

Distance: the largest gap between two shapes, upper or lower surface, anywhere
along the chord, as a fraction of chord. The trailing-edge thickness is left
out of the distance, so two files of one section that differ only in their
trailing edge still count as the same section; the drawing includes it.

Thresholds, from scripts/leak_check.py (M3 week 3):
    < 0.002   the same section, to within digitisation noise
    < 0.005   a close relative: about a one-percent change in thickness
leak_check measured them on the 16 surface weights alone. The distance here
also includes the leading-edge term (since 10 Nov: without it, sections that
differ only at the nose read as identical), which changes shapes only near the
nose, so the thresholds are kept.

The distance itself is geometry. M6 measured how the networks' error grows with
it (write-up Sec. VII.C, results/m6_calibration_distance_v2.md): MAE in cl of
0.023-0.031 within 0.01 chord, 0.052 at 0.01-0.02 (1.6 times the corpus value)
and 0.144 beyond 0.02 (4.3 times). describe() warns beyond FAR and VERY_FAR.
"""

from __future__ import annotations

from functools import cache
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
WEIGHTS = [f"u{i}" for i in range(8)] + [f"l{i}" for i in range(8)]
PARAMS = WEIGHTS + ["le_weight", "te_thickness"]      # the 18 CST numbers, in this order
SAME_SECTION = 0.002
CLOSE_RELATIVE = 0.005
FAR = 0.01          # M6 calibration: beyond this, cl error about 1.6 times the corpus value
VERY_FAR = 0.02     # and beyond this, about 4 times (write-up Sec. VII.C)

# The chord grid, dense at both edges, and the pieces of the CST shape on it.
# N1 = 0.5, N2 = 1, eight weights per side: the dataset's settings (geometry.py).
X = (1 - np.cos(np.linspace(0.0, np.pi, 201))) / 2
_BASIS = np.stack([comb(7, i) * X**i * (1 - X) ** (7 - i) for i in range(8)], axis=1)
_CLASS = np.sqrt(X) * (1 - X)
_LEM = X * (1 - X) ** 8.5           # Kulfan's leading-edge mode, the same on both surfaces


def surfaces(params: np.ndarray, *, te: bool = True) -> np.ndarray:
    """(n, 18) CST parameters in PARAMS order -> (n, 402): the upper surface's y on X,
    then the lower's. te=False leaves the trailing-edge thickness out."""
    p = np.atleast_2d(np.asarray(params, dtype=np.float64))
    le = p[:, 16:17] * _LEM
    half_te = (p[:, 17:18] * X / 2) if te else 0.0
    upper = (p[:, :8] @ _BASIS.T) * _CLASS + le + half_te
    lower = (p[:, 8:16] @ _BASIS.T) * _CLASS + le - half_te
    return np.hstack([upper, lower])


def shapes_file(data_version: str) -> Path:
    return DATA_DIR / f"corpus_shapes_{data_version}.csv"


@cache
def _corpus(data_version: str) -> tuple[np.ndarray, np.ndarray] | None:
    """(names, parameters) for one data version, read once; None if the file isn't there."""
    path = shapes_file(data_version)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return df["airfoil"].to_numpy(), df[PARAMS].to_numpy(np.float64)


@cache
def _corpus_surfaces(data_version: str) -> np.ndarray:
    return surfaces(_corpus(data_version)[1], te=False)


def nearest(cst_row: dict, data_version: str) -> tuple[str, float] | None:
    """(name, distance as a fraction of chord) of the closest training airfoil,
    or None when no shapes file exists for this data version."""
    corpus = _corpus(data_version)
    if corpus is None:
        return None
    s = surfaces([cst_row[c] for c in PARAMS], te=False)
    d = np.abs(_corpus_surfaces(data_version) - s).max(axis=1)
    i = int(np.argmin(d))
    return str(corpus[0][i]), float(d[i])


def contour(name: str, data_version: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(x, upper y, lower y) of one training airfoil, from all 18 parameters, for
    drawing beside a new shape; None if it isn't in the file."""
    corpus = _corpus(data_version)
    if corpus is None or name not in corpus[0]:
        return None
    s = surfaces(corpus[1][int(np.flatnonzero(corpus[0] == name)[0])])[0]
    return X, s[: len(X)], s[len(X):]


def describe(result: tuple[str, float] | None) -> str:
    """One line for the page."""
    if result is None:
        return "not available for this model's data version"
    name, d = result
    text = f"{name}, {100 * d:.2f} % chord away"
    if d < SAME_SECTION:
        return f"{text}: the same section, so this shape is in the training set"
    if d < CLOSE_RELATIVE:
        return f"{text}: a close relative"
    if d > VERY_FAR:
        return (f"{text} ⚠⚠ farther than 2 % chord: in tests, errors here were about "
                "4 times the typical value")
    if d > FAR:
        return (f"{text} ⚠ farther than 1 % chord: in tests, errors here were about "
                "1.6 times the typical value")
    return text
