"""
Assign each M2 airfoil to one of K cross-validation folds, and freeze the
result to a file that gets committed.

Session C, M3 week 1. The fold file is the reproducibility anchor for every
M3 number: GBM, MLP and the NeuralFoil reference are all scored on the same
test airfoils, or the comparison means nothing. It lives in configs/ rather
than data/ because data/ is gitignored and regenerable, and this must not be.

    uv run scripts/make_folds.py              # write configs/m3_folds_v1.csv
    uv run scripts/make_folds.py --check      # verify an existing file, no write

Output columns: airfoil, fold
`airfoil` carries the .dat suffix, matching m2_polars_v1.csv and
geometry_cst18_v1.csv, so build_dataset.py joins on it without massaging.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MANIFEST = Path("configs/airfoils_m2.txt")
OUT = Path("configs/m3_folds_v1.csv")
POLARS = Path("data/processed/m2_polars_v1.csv")

N_FOLDS = 5
SEED = 42


def read_manifest(path: Path = MANIFEST) -> list[str]:
    """Airfoil keys from the manifest, with the .dat suffix, comments dropped.

    The manifest opens with a 10-line '#' header recording the exclusion
    counts. Left in, those lines become airfoil names.
    """
    names = [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    return [f"{n.removesuffix('.dat')}.dat" for n in names]


def assign_folds(names: list[str], n_folds: int = N_FOLDS,
                 seed: int = SEED) -> np.ndarray:
    """Return an int array of fold ids, one per entry of `names`, aligned by
    position.

    Contract the checks below enforce:
      - every value in range(n_folds)
      - fold sizes differ by at most 1  (1628 / 5 -> 325, 325, 326, 326, 326)
      - same seed, same assignment, every time
      - assignment does not depend on the manifest's own ordering only --
        i.e. it is shuffled, not `i % n_folds` over an alphabetical list

    That last one is the reason not to reach for sklearn's GroupKFold here:
    it does not shuffle by default, so consecutive names in the manifest --
    which are alphabetical, so often variants of the same section -- would
    land together. Do the shuffle explicitly with
    numpy.random.default_rng(seed) so the seed is visible in the diff.
    """
    rng = np.random.default_rng(seed=seed)
    #number of elements to shuffle
    n = len(names)
    # np.arange generates a vector of evenly distributed values to n, 
    # % operator is remainder of division
    fold_ids = np.arange(n) % n_folds
    #shuffle the fold id's
    rng.shuffle(fold_ids)
    
    return fold_ids


def verify(df: pd.DataFrame, n_folds: int = N_FOLDS) -> None:
    """Assertions that outlive this script. Run on write and on --check."""
    #counts is an array of how many airfoils are in each fold, sorted by fold id
    counts = df["fold"].value_counts().sort_index()

    # flag duplicate names
    assert df["airfoil"].is_unique, "duplicate airfoil in fold file"
    #asserts whether the number of folds in "fold" corresponds to the specified number of folds
    assert set(df["fold"]) == set(range(n_folds)), f"folds present: {sorted(set(df['fold']))}"
    #check umbalanced folds
    assert counts.max() - counts.min() <= 1, f"unbalanced folds:\n{counts}"

    # The leak check, stated as the thing it is: no airfoil appears on both
    # sides of any split. Trivially true given is_unique, but written out so
    # that the day someone changes how folds are built, this fails loudly.
    for k in range(n_folds):
        test = set(df.loc[df["fold"] == k, "airfoil"])
        train = set(df.loc[df["fold"] != k, "airfoil"])
        assert not (test & train), f"fold {k}: {len(test & train)} airfoils on both sides"

    #check that polars reference the airfoil profiles one by one and no extra/missing present
    if POLARS.is_file():
        polar_keys = set(pd.read_csv(POLARS, usecols=["airfoil"])["airfoil"].unique())
        missing = polar_keys - set(df["airfoil"])
        extra = set(df["airfoil"]) - polar_keys
        assert not missing and not extra, (
            f"{len(missing)} polars unassigned, {len(extra)} folds without polars"
        )

    print(f"{len(df)} airfoils, {n_folds} folds, sizes {counts.tolist()}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="verify the existing fold file instead of writing one")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--n-folds", type=int, default=N_FOLDS)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    if args.check:
        #verify the existing fold file, no write
        verify(pd.read_csv(args.out), args.n_folds)
        return

    if args.out.exists():
        raise SystemExit(
            f"{args.out} exists. Refusing to overwrite -- every M3 result is "
            f"keyed to it. Delete it deliberately, or bump to _v2."
        )

    names = read_manifest()
    print(f"{len(names)} airfoils from {MANIFEST}")

    #constructs a dataframe with the airfoil names and their assigned folds
    df = pd.DataFrame({
        "airfoil": names,
        "fold": assign_folds(names, args.n_folds, args.seed),
    }).sort_values("airfoil", ignore_index=True)
    #verify the dataframe before writing it out, so that a bad assignment is never committed
    verify(df, args.n_folds)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {args.out}  --  git add it")


if __name__ == "__main__":
    main()