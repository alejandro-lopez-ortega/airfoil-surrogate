"""
Does each saved model, loaded in a fresh process, give back its own predictions?

    uv run scripts/check_bundles.py models/mlp_tuned_v2 results/m3_oof_mlp_tuned_v2.parquet
    uv run scripts/check_bundles.py models/mlp_tuned_v2 results/m3_oof_mlp_tuned_v2.parquet --device cpu

M4 week 2. models/<model>_<v>/fold<k>.pt is the network run_cv.py trained with
fold k held out (train_mlp.save_bundle). This loads each file found, predicts
fold k's rows from the dataset, and compares with the out-of-fold predictions
that same training run wrote. Nothing is retrained.

On the device the model was trained on, the difference should be exactly 0.
With --device cpu a GPU-trained model is run on the CPU: expect small and not
zero -- that number is the tolerance M5's serving test will need.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train_gbm import DATASET, TARGETS
from train_mlp import DEVICE, load_bundle, predict_bundle

KEY = ["airfoil", "re", "alpha"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("oof", type=Path)
    ap.add_argument("--device", default=str(DEVICE))
    args = ap.parse_args()
    device = torch.device(args.device)

    files = sorted(args.model_dir.glob("fold*.pt"))
    if not files:
        raise SystemExit(f"no fold*.pt in {args.model_dir}")
    df = pd.read_parquet(DATASET)
    oof = pd.read_parquet(args.oof)

    _, _, b = load_bundle(files[0], device)
    print(f"{args.model_dir}: {len(files)} file(s), hidden {b['hidden']}, data {b['data_version']}, "
          f"commit {b['commit']}, predicting on {device}")
    worst = 0.0
    for f in files:
        fold = int(f.stem.removeprefix("fold"))
        test = df[df["fold"] == fold]
        new = predict_bundle(f, test, device)
        old = oof[oof["fold"] == fold]
        m = test[KEY].assign(**{f"{t}_new": new[t] for t in TARGETS}).merge(
            old, on=KEY, validate="one_to_one")
        assert len(m) == len(test) == len(old), f"fold {fold}: row sets differ"
        d = {t: float(np.abs(m[f"{t}_new"] - m[f"{t}_pred"]).max()) for t in TARGETS}
        worst = max(worst, *d.values())
        print(f"  fold {fold}  {len(m):>6,} rows   max |reloaded - recorded|  "
              + "  ".join(f"{t} {v:.3e}" for t, v in d.items()))
    print(f"worst {worst:.3e}")


if __name__ == "__main__":
    main()
