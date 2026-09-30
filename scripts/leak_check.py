"""Near-duplicate leak check -- M3 week 3.

A few sections are in the UIUC database twice, under two names. If one copy
sat in a training fold and the other in a test fold, the model was scored on a
shape it had effectively already seen, and its held-out error is slightly
flattering. Week-1 decision 2 (NOTES, 14 Sep) deferred this to week 3:
measure it, and state it in the write-up. This is that measurement.

For every airfoil with rows in data v2, it finds the most similar airfoil in a
DIFFERENT fold. Then it reports each model's cl MAE with and without the
airfoils that have a near-twin across folds.

Similarity is a shape distance: the largest gap between two airfoils' CST
surfaces, upper or lower, anywhere along the chord, as a fraction of chord.
It uses the 16 surface weights (u0-u7, l0-l7). The leading-edge and
trailing-edge-thickness terms are left out, so two files of one section that
differ only in trailing-edge treatment still count as twins.

Thresholds, fraction of chord:
    0.001, 0.002   the same section, to within digitisation noise
                   (CST fit residual: median 0.0006, 90th percentile 0.0016)
    0.005          a close relative: about a one-percent change in thickness

    uv run scripts/leak_check.py | tee results/m3_leak_v2.txt

Reads the v2 dataset, the fold file and the out-of-fold prediction files.
Writes nothing.
"""

from __future__ import annotations

import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial.distance import cdist

DATASET = Path("data/processed/m3_dataset_v2.parquet")
FOLDS = Path("configs/m3_folds_v1.csv")
RESULTS = Path("results")
SHIPPED = "m3_oof_mlp_tuned_v2.parquet"
THRESHOLDS = (0.001, 0.002, 0.005)
HEADLINE = 0.002
NOISE_BAR = 0.003                                   # cl MAE, NOTES 23 Sep
KNOWN_TWINS = [("s9104", "s9104bte"), ("goe802a", "goe802b")]   # NOTES 14 and 16 Sep
WU = [f"u{i}" for i in range(8)]
WL = [f"l{i}" for i in range(8)]


def stop(msg: str) -> None:
    sys.exit(
        f"\nSTOP: {msg}\n"
        "Nothing is broken: a file or column name differs from what this "
        "script expects. Send this message to Claude."
    )


def stem(s: pd.Series) -> pd.Series:
    """Airfoil names without '.dat': the polars carry it, the manifest doesn't."""
    return s.astype(str).str.removesuffix(".dat")


def columns_of(path: Path) -> list[str]:
    if not path.exists():
        stop(f"{path} not found. Run this from the repo root.")
    return pq.read_schema(path).names


# -- 1. One set of surface weights per airfoil that has rows in data v2 -------
have = columns_of(DATASET)
missing = [c for c in ["airfoil", *WU, *WL] if c not in have]
if missing:
    stop(f"{DATASET} has no column(s) {missing}. Its columns are: {have}")
ds = pd.read_parquet(DATASET, columns=["airfoil", *WU, *WL])
per_airfoil = ds.groupby("airfoil", observed=True)[WU + WL]
if (per_airfoil.nunique() > 1).any().any():
    stop("an airfoil has more than one set of CST weights in the dataset")
af = per_airfoil.first().reset_index()
af["airfoil"] = stem(af["airfoil"])

if not FOLDS.exists():
    stop(f"{FOLDS} not found. Run this from the repo root.")
folds = pd.read_csv(FOLDS)
if not {"airfoil", "fold"} <= set(folds.columns):
    stop(f"{FOLDS} needs columns airfoil and fold; it has {list(folds.columns)}")
folds["airfoil"] = stem(folds["airfoil"])
af = af.merge(folds[["airfoil", "fold"]], on="airfoil", how="left",
              validate="one_to_one")
if af["fold"].isna().any():
    lost = af.loc[af["fold"].isna(), "airfoil"].head(3).tolist()
    stop(f"{int(af['fold'].isna().sum())} airfoils have no fold, e.g. {lost}")
n = len(af)
print(f"{n} airfoils with rows in data v2 "
      "(expect 1609: 1625 in the manifest, minus 16 that converged nowhere)")

# -- 2. Surfaces on one chord grid, and every pairwise shape distance ---------
x = (1 - np.cos(np.linspace(0.0, np.pi, 201))) / 2          # dense at both edges
bernstein = np.stack([comb(7, i) * x**i * (1 - x) ** (7 - i) for i in range(8)],
                     axis=1)
class_fn = np.sqrt(x) * (1 - x)                             # CST, N1 = 0.5, N2 = 1
surfaces = np.hstack([
    (af[WU].to_numpy() @ bernstein.T) * class_fn,
    (af[WL].to_numpy() @ bernstein.T) * class_fn,
])
dist = cdist(surfaces, surfaces, metric="chebyshev")      # largest |dy|, either surface
np.fill_diagonal(dist, np.inf)

names = af["airfoil"].to_numpy()
fold = af["fold"].to_numpy()
across = np.where(fold[:, None] != fold[None, :], dist, np.inf)
af["twin"] = names[across.argmin(axis=1)]
af["twin_dist"] = across.min(axis=1)

# -- 3. What it found ---------------------------------------------------------
print("\nKnown twins from the notes (shape distance, fraction of chord):")
where = {a.lower(): i for i, a in enumerate(names)}
for a, b in KNOWN_TWINS:
    if a not in where or b not in where:
        print(f"  {a} / {b}: not both in data v2")
        continue
    i, j = where[a], where[b]
    side = ("same fold, so no leak" if fold[i] == fold[j]
            else f"folds {fold[i]} and {fold[j]}, so a possible leak")
    print(f"  {names[i]:<12} {names[j]:<12} {dist[i, j]:.4f}   {side}")

pairs = af[["airfoil", "twin", "twin_dist"]].copy()
pairs["key"] = [tuple(sorted(p)) for p in zip(pairs["airfoil"], pairs["twin"])]
pairs = pairs.sort_values("twin_dist").drop_duplicates("key")
print("\nThe 20 closest pairs in different folds:")
print(pairs.head(20)[["airfoil", "twin", "twin_dist"]]
      .rename(columns={"twin": "closest in another fold", "twin_dist": "distance"})
      .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

print("\nAirfoils with a twin in another fold:")
for t in THRESHOLDS:
    k = int((af["twin_dist"] < t).sum())
    print(f"  within {t:.3f} chord: {k:4d} of {n} ({100 * k / n:.1f}%)")
q = af["twin_dist"].quantile([0.05, 0.5])
print(f"  for scale: the typical airfoil's closest match in another fold is "
      f"{q.loc[0.5]:.4f} away; 5% are closer than {q.loc[0.05]:.4f}")

# -- 4. How much the headline moves without them ------------------------------
files = sorted(p for p in RESULTS.glob("m3_oof*_v2.parquet") if "fold" not in p.name)
if not files:
    stop(f"no {RESULTS}/m3_oof*_v2.parquet files found")
table = []
for path in files:
    if not {"airfoil", "cl", "cl_pred"} <= set(columns_of(path)):
        print(f"  (skipped {path.name}: no airfoil / cl / cl_pred columns)")
        continue
    oof = pd.read_parquet(path, columns=["airfoil", "cl", "cl_pred"])
    oof["airfoil"] = stem(oof["airfoil"])
    err = (oof["cl_pred"] - oof["cl"]).abs()
    row = {"model file": path.name, "all airfoils": err.mean()}
    for t in THRESHOLDS:
        twins = oof["airfoil"].isin(af.loc[af["twin_dist"] < t, "airfoil"])
        row[f"without <{t}"] = err[~twins].mean()
    twins = oof["airfoil"].isin(af.loc[af["twin_dist"] < HEADLINE, "airfoil"])
    row[f"twins <{HEADLINE} only"] = err[twins].mean() if twins.any() else np.nan
    table.append(row)
if not table:
    stop("no out-of-fold file had airfoil, cl and cl_pred columns")
table = pd.DataFrame(table)
print("\ncl MAE on held-out rows: all airfoils, and without those that have "
      "a twin in another fold")
print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

shipped = table[table["model file"] == SHIPPED]
if shipped.empty:
    print(f"\n({SHIPPED} not found, so no write-up line; the table has the numbers.)")
else:
    r = shipped.iloc[0]
    k = int((af["twin_dist"] < HEADLINE).sum())
    before, after = r["all airfoils"], r[f"without <{HEADLINE}"]
    inside = "inside" if abs(after - before) < NOISE_BAR else "OUTSIDE"
    print(f"\nFor the write-up: {k} of {n} airfoils have a twin in another fold "
          f"whose surfaces are within {HEADLINE} chord everywhere. Leaving them "
          f"out moves the shipped model's cl MAE from {before:.4f} to "
          f"{after:.4f} ({after - before:+.4f}, {inside} the {NOISE_BAR} "
          f"noise bar).")
