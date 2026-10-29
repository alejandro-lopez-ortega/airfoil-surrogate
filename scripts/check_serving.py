"""
Does the serving path, starting from each .dat file, give the committed predictions?

    uv run scripts/check_serving.py models/mlp_tuned_v2 results/m3_oof_mlp_tuned_v2.parquet
    uv run scripts/check_serving.py models/mlp_tuned_v2 results/m3_oof_mlp_tuned_v2.parquet --device cpu

M5 week 1. check_bundles.py asks whether a saved network reloads; this asks
whether the whole serving path does: for every airfoil and Re, its .dat file
-> CST-18 -> the one member that never saw it (members=[fold]) -> a polar,
compared with the out-of-fold predictions committed at M3.

Two checks, two bars:
  inputs   the 20 features, cast to float32 as the network sees them, equal the
           dataset's bit for bit. Exact, because any difference here is a bug.
  outputs  within --tol (1e-5). Not 0: a 41-row batch makes the matmuls sum in
           a different order than training's 59k-row batch (27 Oct, n0012: 1.4e-6).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from airfoil_surrogate.features import FEATURES, TARGETS
from airfoil_surrogate.geometry import fit_cst18, load_coordinates
from airfoil_surrogate.surrogate import Surrogate, features_frame, predict_polar
from train_gbm import DATASET

RAW_DIR = Path("data/raw/uiuc")
KEY = ["airfoil", "re", "alpha"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("oof", type=Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tol", type=float, default=1e-5)
    args = ap.parse_args()

    s = Surrogate.load(args.model_dir, args.device)
    df = pd.read_parquet(DATASET)
    oof = pd.read_parquet(args.oof)
    preds = [f"{t}_pred" for t in TARGETS]
    cols = KEY + ["fold"] + [c for c in FEATURES if c not in KEY]
    rows = df[cols].merge(oof[KEY + preds], on=KEY, validate="one_to_one")
    assert len(rows) == len(df) == len(oof), "dataset and OOF file cover different rows"
    print(f"{args.model_dir}: {s.n_members} members, data {s.data_version}, commit {s.commit}, "
          f"on {args.device}; {rows['airfoil'].nunique()} airfoils, {len(rows):,} rows")

    worst = {t: 0.0 for t in TARGETS}
    bad_inputs, bad_outputs = [], []
    t0 = time.perf_counter()
    for n, (airfoil, g_af) in enumerate(rows.groupby("airfoil", sort=True), start=1):
        k = int(g_af["fold"].iloc[0])
        coords = load_coordinates(RAW_DIR / airfoil)
        cst, _ = fit_cst18(coords, airfoil.removesuffix(".dat"))
        for re, g in g_af.groupby("re"):
            g = g.sort_values("alpha")
            alphas = g["alpha"].to_numpy()

            # TODO 1, inputs: features_frame(cst, re, alphas) and g[FEATURES], both
            #   .to_numpy(np.float32), must be equal (np.array_equal). If not, append
            #   (airfoil, re) to bad_inputs.
            X1 = features_frame(cst, re, alphas).to_numpy(np.float32)
            X2 = g[FEATURES].to_numpy(np.float32)
            if not np.array_equal(X1, X2):
                bad_inputs.append((airfoil, re))

            # TODO 2, outputs: polar, _ = predict_polar(s, coords, re, alphas,
            #   name=airfoil.removesuffix(".dat"), members=[k]). For each target t,
            #   d = max |polar[t] - g[f"{t}_pred"]| (compare .to_numpy() arrays: both are
            #   in alpha order). Keep the largest per target in worst[t]. If any d > tol,
            #   append (airfoil, re, the three d) to bad_outputs.
            polar, _ = predict_polar(s, coords, re, alphas, name=airfoil.removesuffix(".dat"), members=[k])
            d = {t: float(np.abs(polar[t].to_numpy() - g[f"{t}_pred"].to_numpy()).max())
                 for t in TARGETS}
            for t in TARGETS:
                worst[t] = max(worst[t], d[t])
            if max(d.values()) > args.tol:
                bad_outputs.append((airfoil, re, d))

        if n % 200 == 0:
            print(f"  {n:>5} airfoils  {time.perf_counter() - t0:6.1f} s")

    seconds = time.perf_counter() - t0
    print(f"{n} airfoils in {seconds:.1f} s")
    print(f"inputs:  {len(bad_inputs)} (airfoil, re) groups differ in float32")
    for b in bad_inputs[:10]:
        print("   ", b)
    print("outputs: max |served - recorded|  " + "  ".join(f"{t} {v:.3e}" for t, v in worst.items()))
    for b in bad_outputs[:10]:
        print("   ", b)
    w = max(worst.values())
    print(f"worst {w:.3e}  (tol {args.tol:g})")
    if bad_inputs or w > args.tol:
        raise SystemExit(1)


if __name__ == "__main__":
    main()