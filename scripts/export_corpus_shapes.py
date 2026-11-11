"""
Writes the training airfoils' shapes for the page's "closest training airfoil" line.

    uv run scripts/export_corpus_shapes.py

M5 week 3. One row per airfoil that has rows in the dataset (data v2: 1,609),
its name without ".dat" and its 16 CST surface weights, read from the dataset
the networks were trained on, so the names and numbers are exactly theirs.
Output: src/airfoil_surrogate/data/corpus_shapes_<version>.csv, committed with
the package (~300 KB). Run once per data version.

Check at the end: every airfoil's nearest neighbour in the file is itself, at
distance 0, through the same code the page uses.
"""

from __future__ import annotations

import pandas as pd

from airfoil_surrogate.corpus import WEIGHTS, nearest, shapes_file
from train_gbm import DATASET
from versions import DATA_VERSION

EXPECTED = {"v2": 1609}           # NOTES 24 Sep: 1,625 in the manifest, minus 16 that never converged


def main() -> None:
    ds = pd.read_parquet(DATASET, columns=["airfoil", *WEIGHTS])
    per_airfoil = ds.groupby("airfoil", observed=True)[WEIGHTS]
    assert (per_airfoil.nunique() <= 1).all().all(), "an airfoil has two sets of weights"
    shapes = per_airfoil.first().reset_index()
    shapes["airfoil"] = shapes["airfoil"].astype(str).str.removesuffix(".dat")
    shapes = shapes.sort_values("airfoil").reset_index(drop=True)
    if DATA_VERSION in EXPECTED:
        assert len(shapes) == EXPECTED[DATA_VERSION], f"{len(shapes)} airfoils, expected {EXPECTED[DATA_VERSION]}"

    out = shapes_file(DATA_VERSION)
    out.parent.mkdir(parents=True, exist_ok=True)
    shapes.to_csv(out, index=False, float_format="%.10g")
    print(f"data {DATA_VERSION}: {len(shapes)} airfoils -> {out} ({out.stat().st_size / 1024:.0f} KB)")

    # Read back through the page's own code: each airfoil must find itself.
    worst, wrong = 0.0, []
    for row in shapes.to_dict("records"):
        name, d = nearest(row, DATA_VERSION)
        worst = max(worst, d)
        if name != row["airfoil"] and d > 1e-8:     # a twin under another name is fine
            wrong.append((row["airfoil"], name, d))
    print(f"self-check: largest distance to itself {worst:.1e} chord; "
          f"{len(wrong)} airfoils found something else first")
    for w in wrong[:5]:
        print("   ", w)
    if worst > 1e-8 or wrong:
        raise SystemExit(1)
    print(f"done. Commit {out}.")


if __name__ == "__main__":
    main()
