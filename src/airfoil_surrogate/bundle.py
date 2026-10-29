"""The saved model: one file per network with everything a fresh process needs to predict.

Weights, the standardiser's four vectors, the feature and target lists, each
target's training range, the data version and the commit. Needs torch, numpy
and pandas, and nothing from scripts/ or configs/.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from airfoil_surrogate.features import FEATURES, TARGETS


class Standardizer:
    """Per-column mean and std for the 20 features and the 3 targets, fitted on
    the TRAINING rows only.

    Contract, which the gate and `fit_predict_mlp` both rely on:

        sc = Standardizer().fit(train)          # returns self
        Xz = sc.transform_features(df)          # (n, 20) float32 ndarray
        yz = sc.transform_targets(df)           # (n, 3)  float32 ndarray
        y  = sc.inverse_transform_targets(yz)   # (n, 3) back in cl / log10_cd / cm

    Store `x_mean`, `x_std` (shape (20,)) and `y_mean`, `y_std` (shape (3,)) as
    attributes, in FEATURES and TARGETS order. float32 out, because that is what
    the tensors are; float64 in, because a std computed in float32 over 190k rows
    loses digits you will not get back.

    WHY THIS IS THE LEAK-CRITICAL PIECE. Fit on `train` and nothing else. Not
    train+val, not the whole dataset. It is the third appearance of the same
    trap this milestone -- the outer fold split, then the validation carve-out
    by airfoil, now the scaler -- and it is the quietest of the three, because
    leaking through a mean and a std costs you maybe 0.001 on cl, which looks
    like a good week rather than a bug.

    WHY TARGETS TOO, not just inputs (week-2 decision 2). One network predicts
    all three. By variance cl is O(0.1), log10_cd O(0.1), cm O(0.003), so an
    unscaled summed MSE is dominated by cl and the joint model is a cl model
    with two decorative outputs. Check your own numbers with
    `df[TARGETS].var()` before you believe that ratio -- mine is an estimate.

    Assert every std > 0 in `fit`. A constant column is a division by zero,
    which gives NaN weights by step 2 and an error message about the loss being
    nan, 300 lines away from the cause. `te_thickness` is the realistic
    candidate: it is exactly 0.0 whenever the least-squares fit fell back to a
    pinned trailing edge, so on some training subsets it could be constant.

    Suggested body:
        self.x_mean = train[FEATURES].to_numpy(np.float64).mean(axis=0)
        self.x_std  = train[FEATURES].to_numpy(np.float64).std(axis=0)
        ... same for TARGETS ...
        assert (self.x_std > 0).all(), <name the offending columns>
        then cast all four to float32 and return self

    The checks that say it worked, in Session B's order:
      1. transform_features(train) has column means ~0 and stds ~1 to 1e-6
      2. inverse_transform_targets(transform_targets(train)) == train[TARGETS]
         to ~1e-6
      3. transform_features(val) has column means NOT exactly zero. Close to
         zero, because val airfoils resemble train airfoils. Exactly zero means
         you fitted on the frame you are transforming.

    Be clear about what check 3 does NOT catch. It catches fitting on `val`
    itself. It does not catch fitting on train+val, or on the whole dataset:
    measured here, the largest val column offset goes 0.55 -> 0.43, which is
    smaller but nowhere near zero and looks like nothing. That leak is invisible
    to any assertion -- the only defence is that `fit` is called on `train` and
    on no other frame, which is why the call site is inside the harness-facing
    code and not somewhere convenient.
    """

    
    def fit(self, train: pd.DataFrame) -> Standardizer:
        self.x_mean = train[FEATURES].to_numpy(np.float64).mean(axis=0)
        self.x_std  = train[FEATURES].to_numpy(np.float64).std(axis=0)
        self.y_mean = train[TARGETS].to_numpy(np.float64).mean(axis=0)
        self.y_std  = train[TARGETS].to_numpy(np.float64).std(axis=0)
        assert (self.x_std > 0).all(), "Offending columns: " + ", ".join(
            col for col, std in zip(FEATURES, self.x_std) if std <= 0
        )
        assert (self.y_std > 0).all(), "Constant target column(s): " + ", ".join(
            col for col, std in zip(TARGETS, self.y_std) if std <= 0
        )
        self.x_mean = self.x_mean.astype(np.float32)
        self.x_std  = self.x_std.astype(np.float32)
        self.y_mean = self.y_mean.astype(np.float32)
        self.y_std  = self.y_std.astype(np.float32)
        return self
        # raise NotImplementedError("Standardizer is yours -- Session B")

    def transform_features(self, df: pd.DataFrame) -> np.ndarray:
        return (df[FEATURES].to_numpy(np.float32) - self.x_mean) / self.x_std

    def transform_targets(self, df: pd.DataFrame) -> np.ndarray:
        return (df[TARGETS].to_numpy(np.float32) - self.y_mean) / self.y_std

    def inverse_transform_targets(self, z: np.ndarray) -> np.ndarray:
        return z * self.y_std + self.y_mean

# ----------------------------------------------------------------------------
def build_mlp(hidden: list[int], n_in: int = len(FEATURES),
              n_out: int = len(TARGETS)) -> nn.Sequential:
    """Fully connected, SiLU between layers, linear head.

    `hidden=[]` gives a bare Linear(n_in, n_out) -- no activation anywhere, so
    the model is exactly linear regression and the gate below has a closed-form
    answer to compare against. That case is the reason this function takes a
    list rather than (width, depth).
    """
    #initialize the list of layers for the MLP
    layers: list[nn.Module] = []
    #number of input features for the first layer
    prev = n_in
    #loop over hidden layers and add them to the list of layers, if hidden=[] this loop is skipped
    for width in hidden:
        #add a linear layer followed by a SiLU activation
        layers += [nn.Linear(prev, width), nn.SiLU()]
        prev = width
    #add the final linear layer to produce the output
    layers.append(nn.Linear(prev, n_out))
    return nn.Sequential(*layers)

@torch.no_grad()
def predict(model: nn.Module, X: torch.Tensor) -> np.ndarray:
    """(n, 3) in z-units. Caller inverse-transforms."""
    model.eval()
    return model(X).cpu().numpy()

# ----------------------------------------------------------------------------
# The saved model (M4 week 2). Until now fit_predict_mlp returned predictions
# and threw the network away; M5 cannot serve what was never saved.
# ----------------------------------------------------------------------------
def save_bundle(path, model, sc, params, train, *, data_version: str, commit: str) -> None:
    """Everything a fresh process needs to predict, in one file.

    The weights alone are not a model: without the standardiser's four vectors
    they map z-scores to z-scores, and without the feature list nobody knows
    which column goes where. Tensors, lists and strings only -- torch.load's
    default (weights_only=True) refuses numpy arrays, so the standardiser's
    statistics are stored as tensors. Weights are moved to the CPU first, so
    the file loads on a machine with no GPU.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "hidden": list(params["hidden"]),
        "features": list(FEATURES),
        "targets": list(TARGETS),
        "x_mean": torch.tensor(sc.x_mean), "x_std": torch.tensor(sc.x_std),
        "y_mean": torch.tensor(sc.y_mean), "y_std": torch.tensor(sc.y_std),
        # the range of each target in THIS model's training rows: what the
        # clamp uses, and what a caller needs to flag an out-of-range prediction
        "y_min": torch.tensor(train[TARGETS].min().to_numpy(np.float64)),
        "y_max": torch.tensor(train[TARGETS].max().to_numpy(np.float64)),
        "data_version": data_version,
        "commit": commit,
    }, path)


def load_bundle(path, device="cpu"):
    """(model, standardiser, bundle) from a file written by save_bundle."""
    device = torch.device(device)
    b = torch.load(path, map_location=device, weights_only=True)
    assert b["features"] == FEATURES and b["targets"] == TARGETS, (
        f"{path} was trained on different columns, or a different column order, "
        f"than this code uses: {b['features']} -> {b['targets']}"
    )
    model = build_mlp(b["hidden"], len(b["features"]), len(b["targets"])).to(device)
    model.load_state_dict(b["state_dict"])
    model.eval()
    sc = Standardizer()
    for name in ("x_mean", "x_std", "y_mean", "y_std"):
        setattr(sc, name, b[name].cpu().numpy())
    return model, sc, b


def predict_bundle(path, df, device="cpu", clamp=False):
    """Original-unit predictions for any frame that carries FEATURES."""
    model, sc, b = load_bundle(path, device)
    X = torch.as_tensor(sc.transform_features(df), dtype=torch.float32, device=device)
    y_hat = sc.inverse_transform_targets(predict(model, X))
    if clamp:
        y_hat = np.clip(y_hat, b["y_min"].cpu().numpy(), b["y_max"].cpu().numpy())
    return {t: y_hat[:, i] for i, t in enumerate(TARGETS)}