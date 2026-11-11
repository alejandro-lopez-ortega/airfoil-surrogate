"""The training airfoils' shapes, for one question: which is closest to a new shape?

The served networks were trained on every airfoil with converged rows in the
data version they record (data v2: 1,609 airfoils). Their 16 CST surface weights
(u0..u7, l0..l7) ship with the package in data/corpus_shapes_<version>.csv,
written once by scripts/export_corpus_shapes.py and committed.

Distance: the largest gap between two airfoils' CST surfaces, upper or lower,
anywhere along the chord, as a fraction of chord. The same measure as
scripts/leak_check.py (M3 week 3). The leading-edge weight and the trailing-edge
thickness are left out, so two files of one section that differ only in their
trailing edge still count as the same section.

Thresholds, from leak_check.py:
    < 0.002   the same section, to within digitisation noise
    < 0.005   a close relative: about a one-percent change in thickness

This is a statement about geometry only. It says nothing about error.
"""

from __future__ import annotations

from functools import cache
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
WEIGHTS = [f"u{i}" for i in range(8)] + [f"l{i}" for i in range(8)]
SAME_SECTION = 0.002
CLOSE_RELATIVE = 0.005

# The CST surfaces on one chord grid, dense at both edges. N1 = 0.5, N2 = 1.
_X = (1 - np.cos(np.linspace(0.0, np.pi, 201))) / 2
_BASIS = np.stack([comb(7, i) * _X**i * (1 - _X) ** (7 - i) for i in range(8)], axis=1)
_CLASS = np.sqrt(_X) * (1 - _X)


def surfaces(weights: np.ndarray) -> np.ndarray:
    """(n, 16) surface weights -> (n, 402): the upper surface, then the lower, on _X."""
    w = np.atleast_2d(np.asarray(weights, dtype=np.float64))
    return np.hstack([(w[:, :8] @ _BASIS.T) * _CLASS, (w[:, 8:] @ _BASIS.T) * _CLASS])


def shapes_file(data_version: str) -> Path:
    return DATA_DIR / f"corpus_shapes_{data_version}.csv"


@cache
def _corpus(data_version: str) -> tuple[np.ndarray, np.ndarray] | None:
    """(names, surfaces) for one data version, read once; None if the file isn't there."""
    path = shapes_file(data_version)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return df["airfoil"].to_numpy(), surfaces(df[WEIGHTS].to_numpy())


def nearest(cst_row: dict, data_version: str) -> tuple[str, float] | None:
    """(name, distance as a fraction of chord) of the closest training airfoil,
    or None when no shapes file exists for this data version."""
    corpus = _corpus(data_version)
    if corpus is None:
        return None
    names, surf = corpus
    s = surfaces([cst_row[c] for c in WEIGHTS])
    d = np.abs(surf - s).max(axis=1)
    i = int(np.argmin(d))
    return str(names[i]), float(d[i])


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
    return text
