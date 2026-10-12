"""
The torch pipeline, built around a model whose right answer is known.

Session B, M3 week 2. Nothing about the network is interesting today. Every
piece of plumbing the MLP needs -- standardisation, tensors on the device,
minibatching, a training loop, predictions back in original units -- gets built
around `hidden=[]`, which is not a network at all but a bare Linear(20, 3), i.e.
linear regression. Its exact answer is available from np.linalg.lstsq in one
line, so the whole path can be checked before anything unknown is attempted.

    uv run scripts/train_mlp.py --gates      # Session B: hidden=[] vs lstsq, ~1 min
    uv run scripts/train_mlp.py --overfit    # Session C: can v0 memorise 10 airfoils?
    uv run scripts/train_mlp.py              # Session C: v0 on fold 0, seed 42
    uv run scripts/train_mlp.py --seed 7     # Session D: the seed study, one run each

Same shape as Session B of week 1, where feeding fitted CST parameters to
NeuralFoil and getting CL = 0.5580 proved the geometry path before any model
depended on it. A known answer, reproduced through new code.

WHAT THE GATE CANNOT CATCH
--------------------------
Predicting the test rows in shuffled order. lstsq and torch would both be
wrong the same way only if the shuffle happened upstream of both, which it
cannot here -- but if you later add a permutation inside fit_predict_mlp, this
gate stays green while every MAE is garbage. The guard for that is
cv_harness._check_preds plus the fact that `test` is never shuffled.

WHY NOT A DataLoader
--------------------
295,653 x 23 float32 is 27 MB. The whole dataset lives on the GPU and
minibatches are slices of a randperm. A DataLoader would spend its time
collating 1,024 rows in Python while the 5090 idles. Week-2 decision 6.
"""

from __future__ import annotations

import argparse
import copy  # noqa: F401 -- train_early_stopping needs it; see the trap in its docstring
import time

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from train_gbm import (
    DATASET, RESULTS, FEATURES, TARGETS, SEED,
    split_train_val, compute_floor, metrics, git_hash,
)
from analyze_cv import lift_curve_slopes

from tail_diagnostics import tail_diagnostics


from versions import DATA_VERSION, FIGS, versioned  # noqa: E402
from train_config import PROTOCOL, model_config  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# v0, frozen in week-2 decision 3. Boring on purpose: everything interesting is
# a Friday experiment measured against this. Session C is the first user; today
# only `hidden` is touched.
MLP_PARAMS = model_config("mlp")["params"]

# The sweep's winner (sweep_mlp.py, 30 runs, fold-0 validation, Fri 25 Sep).
# Depth 5 beat depth 3 by 8.7-10% on three-seed means, every depth-5 seed below
# every depth-3 seed; width 1024 over 2048 on cost (2.2%, inside the noise band);
# weight decay barely matters (0 to 0.1 within ~3%); a plateau schedule gained
# nothing. MLP_PARAMS above stays v0 -- what "mlp" has meant in every result.
MLP_TUNED = model_config("mlp_tuned")["params"]

# What early stopping watches, decided Wed 23 Sep, on principle and before any
# result under it existed. Under val MSE one validation airfoil (b707b, an
# ill-conditioned CST fit at 128 sigma) carried 43% of the criterion and in
# effect chose the epoch. MAE gives every row linear pull instead of quadratic,
# and it is the metric we report. Stopping only: the TRAINING loss stays MSE
# (decision 5). Every place that decides or checks "best" reads this constant.
STOP_METRIC = PROTOCOL["stop_metric"]

# The gate's own settings, and the reasons they differ from v0:
#   weight_decay=0  -- the target is the least-squares optimum EXACTLY, and
#                      decay moves the optimum away from it, so a correct
#                      pipeline would fail the comparison for a legitimate reason
#   cosine=True     -- at constant lr Adam orbits the optimum rather than
#                      landing on it: measured 1.3% off lstsq with decay off
#                      against 0.004% with it on, same seed, same epochs. The
#                      gate asks "is the path correct", so the last 1% of
#                      convergence has to be out of the way or it masks a real
#                      bug. v0 keeps a constant LR (decision 3); schedules are
#                      a Friday Round 3 question
GATE_PARAMS = dict(hidden=[], lr=1e-2, weight_decay=0.0,
                   batch_size=1024, max_epochs=300, cosine=True)


# ----------------------------------------------------------------------------
# YOURS
# ----------------------------------------------------------------------------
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

    
    def fit(self, train: pd.DataFrame) -> "Standardizer":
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


def to_tensor(a: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(a, dtype=torch.float32, device=DEVICE)


def train_plain(model: nn.Module, X: torch.Tensor, y: torch.Tensor,
                lr: float, weight_decay: float, batch_size: int,
                max_epochs: int, cosine: bool = False, seed: int = SEED,
                log_every: int = 50) -> list[float]:
    """Train to a fixed epoch count. No early stopping, no validation.

    Session C adds both. Today the point is that the loop runs and the loss
    goes down; a stopping rule would only hide a broken one.

    Returns the per-epoch mean training loss, in z-units -- which is why it is
    never reported as a result.
    """
    #fixes the seed for reproducibility
    torch.manual_seed(seed)
    #build the AdamW optimizer model
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
             if cosine else None)
    #defines the loss function as mean squared error
    loss_fn = nn.MSELoss()
    n = len(X)
    history = []

    for epoch in range(max_epochs):
        #set the model to training mode
        model.train()
        #generate a random permutation of the training indices for this epoch
        perm = torch.randperm(n, device=DEVICE)
        total = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            #zero the gradients for this batch
            opt.zero_grad(set_to_none=True)
            #compute the loss for this batch
            loss = loss_fn(model(X[idx]), y[idx])
            #backpropagate the loss
            loss.backward()
            #update the model parameters
            opt.step()
            #accumulate the total loss
            total += loss.item() * len(idx)
        if sched is not None:
            #update the learning rate scheduler
            sched.step()
        #record the mean training loss for this epoch
        history.append(total / n)
        if log_every and (epoch + 1) % log_every == 0:
            print(f"    epoch {epoch + 1:>4}  train loss {history[-1]:.6f}")

    return history


@torch.no_grad()
def predict(model: nn.Module, X: torch.Tensor) -> np.ndarray:
    """(n, 3) in z-units. Caller inverse-transforms."""
    model.eval()
    return model(X).cpu().numpy()


def lstsq_reference(Xz: np.ndarray, yz: np.ndarray, Xz_test: np.ndarray) -> np.ndarray:
    """The exact least-squares answer on the standardised arrays.

    Same model class as `build_mlp([])`: an affine map from 20 inputs to 3
    outputs. The bias is the leading column of ones.
    """
    #add a column of ones to the input features for the bias term in least-squares
    A = np.column_stack([np.ones(len(Xz)), Xz])
    #apply least-squares to find the weight matrix W
    W, *_ = np.linalg.lstsq(A, yz, rcond=None)
    #multiply the test features (with added bias column) by the weight matrix to get predictions
    return np.column_stack([np.ones(len(Xz_test)), Xz_test]) @ W


@torch.no_grad()
def evaluate(model: nn.Module, X: torch.Tensor, y: torch.Tensor,
             prefix: str = "val_") -> dict[str, float]:
    """Every metric over a whole frame, in z-units, as one flat dict:

        {prefix}loss          MSE over all elements -- what nn.MSELoss computes
                              in training, so val_loss and train_loss share an axis
        {prefix}mae           MAE over all elements -- STOP_METRIC
        {prefix}mse_<target>  per target; reads as roughly (1 - R^2)
        {prefix}mae_<target>  per target

    A dict so the trainer can `row.update(...)` it and never needs editing when
    a metric is added. In z-units each target is scaled by its own training
    spread, so the mean over targets weights cl, log10_cd and cm equally --
    the same weighting the joint network is trained under.

    One forward pass: 47k x 256 floats is nothing on the GPU.

    Leaves the model in eval mode. Mine, not yours, on purpose: the restore
    check below re-runs it after training, and a check that shares its
    definition of "loss" with the thing it checks can only catch the weights
    being wrong -- which is the one thing it is for.
    """
    model.eval()
    err = model(X) - y
    mse_t = (err ** 2).mean(dim=0).tolist()
    mae_t = err.abs().mean(dim=0).tolist()
    out = {f"{prefix}loss": float(np.mean(mse_t)), f"{prefix}mae": float(np.mean(mae_t))}
    for t, a, b in zip(TARGETS, mse_t, mae_t):
        out[f"{prefix}mse_{t}"] = a
        out[f"{prefix}mae_{t}"] = b
    return out

def train_early_stopping(model: nn.Module,
                         X_tr: torch.Tensor, y_tr: torch.Tensor,
                         X_val: torch.Tensor, y_val: torch.Tensor,
                         *, lr: float, weight_decay: float, batch_size: int,
                         max_epochs: int, patience: int,
                         plateau_patience: int | None = None,
                         log_every: int = 10)  -> pd.DataFrame:

    """Train until validation loss stops improving, leave the model holding its
    BEST weights, and return one row per epoch run.

    Monday's `train_plain` is your skeleton: same AdamW, same randperm slicing,
    same MSELoss, same `total += loss.item() * len(idx)`. No scheduler -- v0 is
    constant LR (decision 3). Four things are new.

    1. VALIDATE EVERY EPOCH with `m = evaluate(model, X_val, y_val)`, above.
       It returns a flat dict of every metric, keys already prefixed "val_",
       and leaves the model in EVAL mode --
       so `model.train()` goes at the TOP of each epoch, not once before the
       loop. With no dropout and no batchnorm both modes compute the same
       thing, so getting this wrong costs nothing today. Build the habit
       anyway: a Friday dropout experiment would otherwise train with dropout
       switched off from epoch 2, and nothing would tell you.

    2. TRACK THE BEST on m[STOP_METRIC] -- val MAE since Wed 23 Sep, not
       val_loss. Improvement means strictly less than the best so far. On
       improvement: remember the epoch, save the weights, reset the counter.
       Otherwise add one to it. Stop after `patience` consecutive epochs with
       no improvement -- so if the best is epoch b, the run is exactly
       b + patience epochs long, unless max_epochs comes first. The caller
       asserts that length, so an off-by-one in the counter shows up as a
       clear message rather than as a subtly different model.

    3. SAVE THE WEIGHTS PROPERLY -- the trap of the week. `model.state_dict()`
       returns REFERENCES to the live parameter tensors, not copies:

           best_state = model.state_dict()                  # WRONG

       That dict keeps training along with the model. "Restoring" it at the
       end loads the last epoch's weights into a model that already has them.
       No error, no warning, numbers slightly worse forever. Instead:

           best_state = copy.deepcopy(model.state_dict())   # on improvement
           ...
           model.load_state_dict(best_state)                # after the loop

       The caller re-evaluates validation loss after you return and asserts it
       equals the best one you logged. That assertion is the ONLY thing that
       catches this bug, which is why it lives outside your function.

    4. LOG ONE DICT PER EPOCH, turned into a DataFrame at the end:

           epoch                                     1-based
           train_loss                                as in train_plain
           val_loss                                  from evaluate
           val_mse_cl, val_mse_log10_cd, val_mse_cm  per target, from evaluate
           seconds                                   since training started

       f"val_mse_{t}" for t in TARGETS gets the names right. The per-target
       columns are the point of today's first look: if cl bottoms out at epoch
       40 and cd at 200, one stopping rule for a joint network is a compromise
       -- the first evidence on decision 4.

       Print a line every `log_every` epochs: epoch, train_loss, val_loss, and
       a marker when the epoch was a new best. Worth it for a run this long.

    Do NOT call torch.manual_seed in here. The caller seeds once, BEFORE
    building the model, so one seed controls both the initial weights and the
    batch order -- Thursday's seed study depends on that. (Monday's
    train_plain seeds after the model already exists, which leaves the init
    unseeded. Harmless for the convex linear gate, wrong for this.)

    Reading note for the curves: train_loss is averaged WHILE the weights move
    during the epoch; val_loss is measured at the END of it. In the first few
    epochs, when the weights move fast, train_loss reads high against val_loss.
    That is bookkeeping, not the network generalising better than it fits.

    Returns the history DataFrame. The model is modified in place.
    """
    #build the AdamW optimizer model
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5,
                                                        patience=plateau_patience)
             if plateau_patience else None)
    #defines the loss function as mean squared error
    loss_fn = nn.MSELoss()
    n_tr = len(X_tr)
    history = []
    best_val_loss = float("inf")
    t0 = time.perf_counter()
    since_best = 0
    best_state = None
    for epoch in range(1,max_epochs+1):
        #set the model to training mode
        model.train()
        #generate a random permutation of the training indices for this epoch
        perm = torch.randperm(n_tr, device=DEVICE)
        total = 0.0
        for i in range(0, n_tr, batch_size):
            #select the indices for this batch
            idx = perm[i:i + batch_size]
            #zero the gradients for this batch
            opt.zero_grad(set_to_none=True)
            #compute the loss for this batch
            loss = loss_fn(model(X_tr[idx]), y_tr[idx])
            #backpropagate the loss
            loss.backward()
            #update the model parameters
            opt.step()
            #accumulate the total loss
            total += loss.item() * len(idx)
        #evaluation on the validation set, compute the validation loss and per-target MSE
        m = evaluate(model, X_val, y_val)
        if sched is not None:
            sched.step(m[STOP_METRIC])
        #best so far? strict <, the same definition the checker uses
        improved = m[STOP_METRIC] < best_val_loss
        if improved:
            best_val_loss = m[STOP_METRIC]
            best_state = copy.deepcopy(model.state_dict())
            since_best = 0
        else:
            since_best += 1

        #one row per epoch log
        row = {"epoch": epoch, "train_loss": total / n_tr, **m,
               "seconds": time.perf_counter() - t0, "best": improved,               
               "seconds": time.perf_counter() - t0, "best": improved,
               "lr": opt.param_groups[0]["lr"]}
        # per_target_mse is an array, ZIP with targets so they correspond to a name
        history.append(row)
        
        if log_every and epoch % log_every == 0:
            print(f"    epoch {epoch:>4}  train {row['train_loss']:.6f}  "
                  f"val {m[STOP_METRIC]:.6f}{'  *' if improved else ''}")

        #early stopping check
        if since_best >= patience:
            break

    assert best_state is not None, "val loss never improved on inf -- diverged? (NaN)"
    model.load_state_dict(best_state)
    return pd.DataFrame(history)



def _check_history(history: pd.DataFrame, patience: int, max_epochs: int) -> int:
    """The contract, checked. Returns the best epoch."""
    want = (["epoch", "train_loss", "val_loss", "val_mae", "seconds"]
            + [f"val_{k}_{t}" for k in ("mse", "mae") for t in TARGETS])
    missing = [c for c in want if c not in history.columns]
    assert not missing, f"history is missing columns {missing}"
    assert history["epoch"].tolist() == list(range(1, len(history) + 1)), \
        "epochs must be 1, 2, 3, ... with none skipped"
    assert np.isfinite(history[want].to_numpy(float)).all(), "non-finite value in history"

    best_epoch = int(history.loc[history[STOP_METRIC].idxmin(), "epoch"])
    if len(history) < max_epochs:
        assert len(history) == best_epoch + patience, (
            f"best epoch {best_epoch}, patience {patience}, so the run should be "
            f"{best_epoch + patience} epochs long; it was {len(history)}. "
            f"Check when the no-improvement counter is compared with patience, "
            f"and that the trainer tracks the best on {STOP_METRIC}."
        )
    return best_epoch

# ----------------------------------------------------------------------------
# The saved model (M4 week 2). Until now fit_predict_mlp returned predictions
# and threw the network away; M5 cannot serve what was never saved.
# ----------------------------------------------------------------------------
def save_bundle(path, model: nn.Module, sc: Standardizer, params: dict,
                train: pd.DataFrame) -> None:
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
        "data_version": DATA_VERSION,
        "commit": git_hash(),
    }, path)


def load_bundle(path, device: torch.device = DEVICE):
    """(model, standardiser, bundle) from a file written by save_bundle."""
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


def predict_bundle(path, df: pd.DataFrame, device: torch.device = DEVICE,
                   clamp: bool = False) -> dict[str, np.ndarray]:
    """Original-unit predictions for any frame that carries FEATURES."""
    model, sc, b = load_bundle(path, device)
    X = torch.as_tensor(sc.transform_features(df), dtype=torch.float32, device=device)
    y_hat = sc.inverse_transform_targets(predict(model, X))
    if clamp:
        y_hat = np.clip(y_hat, b["y_min"].cpu().numpy(), b["y_max"].cpu().numpy())
    return {t: y_hat[:, i] for i, t in enumerate(TARGETS)}


def fit_predict_mlp(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame,
                    seed: int = SEED, params: dict | None = None,
                    clamp: bool = False, save_to=None) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Fit an MLP on the training data and predict on the test data.

    Returns:
        preds:   {target: 1-D array}, ORIGINAL units, in test's row order
        history: the trainer's per-epoch DataFrame (the harness stamps the fold)
    """
    p = MLP_PARAMS if params is None else params

    sc = Standardizer().fit(train)          # train, and no other frame
    X_tr, y_tr = to_tensor(sc.transform_features(train)), to_tensor(sc.transform_targets(train))
    X_val, y_val = to_tensor(sc.transform_features(val)), to_tensor(sc.transform_targets(val))
    X_test = to_tensor(sc.transform_features(test))

    # One seed, set BEFORE the model exists: controls init and batch order.
    torch.manual_seed(seed)
    model = build_mlp(p["hidden"]).to(DEVICE)

    history = train_early_stopping(
        model, X_tr, y_tr, X_val, y_val,
        lr=p["lr"], weight_decay=p["weight_decay"], batch_size=p["batch_size"],
        max_epochs=p["max_epochs"], patience=p["patience"],
    )

    # The two checks: the history contract, then the restore.
    _check_history(history, p["patience"], p["max_epochs"])
    best = history[STOP_METRIC].min()
    assert abs(evaluate(model, X_val, y_val)[STOP_METRIC] - best) <= 1e-5 * best, \
        "restore failed"

    if save_to is not None:                 # after the restore: the best epoch's weights
        save_bundle(f"{save_to}.pt", model, sc, p, train)

    # z-units -> original units, then one 1-D array per target.
    y_hat = sc.inverse_transform_targets(predict(model, X_test))
    if clamp:
        # The output clamp: each target kept inside its range in THIS fold's
        # training data -- the physical range the model has evidence for.
        y_hat = np.clip(y_hat, train[TARGETS].min().to_numpy(), train[TARGETS].max().to_numpy())
    preds = {t: y_hat[:, i] for i, t in enumerate(TARGETS)}
    return preds, history


def plot_curves(history: pd.DataFrame, best_epoch: int, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    ax.semilogy(history["epoch"], history["train_loss"], lw=1, label="train")
    ax.semilogy(history["epoch"], history["val_loss"], lw=1, label="val MSE")
    ax.semilogy(history["epoch"], history["val_mae"], lw=1.4, label="val MAE (stops)")
    ax.axvline(best_epoch, ls=":", c="k", lw=1, label=f"best {best_epoch}")
    ax.set(xlabel="epoch", ylabel="z-units", title=f"train MSE, val MSE, val MAE  "
           f"(stopping on {STOP_METRIC})")
    ax.legend(fontsize=8)

    ax = axes[1]
    for t in TARGETS:
        col = f"val_mae_{t}"
        line, = ax.semilogy(history["epoch"], history[col], lw=1, label=t)
        e = history.loc[history[col].idxmin()]
        ax.plot(e["epoch"], e[col], "o", ms=5, color=line.get_color())
    ax.axvline(best_epoch, ls=":", c="k", lw=1)
    ax.set(xlabel="epoch", ylabel="val MAE, z-units",
           title="validation, per target  (dots: each target's own minimum)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------
def run_gate(fold: int = 0) -> None:
    """`hidden=[]` against closed-form least squares, on fold `fold`'s test rows.

    Both go through the SAME standardiser, the SAME inverse transform and the
    SAME scorer -- `metrics()` from train_gbm.py, which the floor and the GBM
    were scored by in week 1. If the two disagree, the disagreement is in the
    torch path, because that is the only thing lstsq does not touch.
    """
    # load the dataset, select entries for the current fold
    df = pd.read_parquet(DATASET)
    test = df[df["fold"] == fold]
    #split into train and validation sets
    train, val = split_train_val(df[df["fold"] != fold])
    print(f"fold {fold}   train {len(train):,} / {train['airfoil'].nunique()} airfoils"
          f"   val {len(val):,}   test {len(test):,}   device {DEVICE}")

    #perform standardization on the training set. sc is class object of Standardizer
    sc = Standardizer().fit(train)

    # The three standardiser checks, run here rather than trusted.
    Xz_train = sc.transform_features(train)
    assert np.abs(Xz_train.mean(axis=0)).max() < 1e-4, "train features not centred"
    assert np.abs(Xz_train.std(axis=0) - 1).max() < 1e-4, "train features not scaled"
    round_trip = sc.inverse_transform_targets(sc.transform_targets(train))
    assert np.abs(round_trip - train[TARGETS].to_numpy()).max() < 1e-4, \
        "target round-trip is lossy"
    val_shift = np.abs(sc.transform_features(val).mean(axis=0)).max()
    assert val_shift > 0, "val standardises to exactly zero mean -- fitted on val"
    print(f"standardiser ok   val mean offset {val_shift:.4f} (want small, not 0)\n")

    #standardize the test set features and the training set targets
    Xz_test = sc.transform_features(test)
    yz_train = sc.transform_targets(train)

    #convert the standardized features and targets to PyTorch tensors
    #does torch.as_tensor(a, dtype=torch.float32, device=DEVICE)
    X = to_tensor(Xz_train)
    y = to_tensor(yz_train)

    #start the training timer
    t0 = time.perf_counter()
    #calls build_mlp to create the model
    model = build_mlp(GATE_PARAMS["hidden"]).to(DEVICE)
    #counts the number of parameters in the model
    n_par = sum(p.numel() for p in model.parameters())
    print(f"model {model}\n{n_par} parameters\n")
    #calls train_plain to train the model
    history = train_plain(
        model, X, y,
        lr=GATE_PARAMS["lr"], weight_decay=GATE_PARAMS["weight_decay"],
        batch_size=GATE_PARAMS["batch_size"], max_epochs=GATE_PARAMS["max_epochs"],
        cosine=GATE_PARAMS["cosine"],
    )
    #stop the training timer and print elapsed time per epoch
    dt = time.perf_counter() - t0
    print(f"\n{dt:.1f}s for {GATE_PARAMS['max_epochs']} epochs "
          f"({1000 * dt / GATE_PARAMS['max_epochs']:.0f} ms/epoch)")

    #make predictions on the test set using the trained model and the least-squares reference
    torch_z = predict(model, to_tensor(Xz_test))
    lstsq_z = lstsq_reference(Xz_train, yz_train, Xz_test)

    #inverse-transform the predictions to the original target space
    preds_torch = {t: sc.inverse_transform_targets(torch_z)[:, i]
                   for i, t in enumerate(TARGETS)}
    preds_lstsq = {t: sc.inverse_transform_targets(lstsq_z)[:, i]
                   for i, t in enumerate(TARGETS)}

    table = pd.concat([
        metrics(test, preds_lstsq, "lstsq"),
        metrics(test, preds_torch, "torch"),
    ], ignore_index=True)
    wide = table.pivot(index="target", columns="model", values="mae")
    wide["ratio"] = wide["torch"] / wide["lstsq"]
    print(f"\nMAE, fold {fold} test rows\n{wide.to_string()}")

    worst = float(np.abs(wide["ratio"] - 1).max())
    print(f"\nworst ratio off 1 by {worst:.4%}   (want < 1%; ~0.01% is typical)")
    print("max |torch - lstsq| per target, z-units: "
          f"{np.abs(torch_z - lstsq_z).max(axis=0).round(4).tolist()}")

    if 0.001 < worst <= 0.01:
        print("\nPASSES, but looser than expected. With the cosine schedule the\n"
              "two should agree to ~0.01%. Worth a look before Session C.")
    if worst > 0.01:
        print("\nGATE FAILED. In order of likelihood:\n"
              "  1. predictions not inverse-transformed (or inverse applied twice)\n"
              "  2. standardiser fitted on the wrong frame\n"
              "  3. test rows predicted in a different order than they are scored\n"
              "  4. MAE taken against standardised truth\n"
              "Only after those: raise lr or epochs. A 10%+ gap is not "
              "an optimisation problem.")
        raise SystemExit(1)
    print("\nGATE PASSED -- the torch path reproduces the closed-form answer.")

    RESULTS.mkdir(exist_ok=True)
    out = versioned(f"m3_mlp_gate_fold{fold}", "md")
    out.write_text(
        f"# M3 Session B: linear gate (hidden=[])\n\n"
        f"- commit: `{git_hash()}`\n"
        f"- fold {fold}, {len(test):,} test rows, device `{DEVICE}`\n"
        f"- {GATE_PARAMS}\n"
        f"- {dt:.1f}s, final train loss {history[-1]:.6f} (z-units)\n\n"
        f"{wide.to_markdown()}\n"
    )
    print(f"wrote {out}")


def run_overfit(n_airfoils: int = 10, seed: int = SEED,
                epochs: int = 300, batch_size: int = 128) -> None:
    """Can v0 memorise a handful of airfoils? If not, nothing else matters.

    ~1,800 rows, 138k parameters, no weight decay. The standardiser is fitted on
    the subset itself, because here the subset IS the training set. Batch 128
    rather than v0's 1024, and a cosine schedule: the question is capacity, not
    patience or convergence -- same reasoning as the linear gate.

    THRESHOLD 30x, and why, measured on synthetic data with your schema:

        linear (hidden=[])                 12x
        3 x Linear(256), NO activations     3x   <- ends at exactly linear's
                                                    per-target losses: stacked
                                                    Linears collapse to one map
        v0, 300 epochs                     93x
        v0, 1500 epochs                    99x

    Broken lands at 3-12x, working at 90x+. 30x sits in the gap with room both
    ways. (Monday's checklist said 100x; that was a guess, and it sits right on
    the edge of what a working v0 reaches.)

    Read the per-target line, not just the ratio. If two targets go to ~0 and
    one stays up, that target has structure that is jagged in alpha, and MLPs
    learn high-frequency structure slowly (spectral bias). Memorisable in
    principle, slow in practice -- not a bug. On synthetic data the laggard was
    cm, which there carries i.i.d. per-row noise. Your cm has none; if anything
    lags on real data it should be cl, on whichever of the 10 oscillate.
    """
    # Prepare the subset of the training data for overfitting test.
    df = pd.read_parquet(DATASET)
    #training set is all folds except 0, split_train_val will create a train/validation split from it
    train, _ = split_train_val(df[df["fold"] != 0])
    #random number generator for selecting airfoils to include in the overfitting subset
    rng = np.random.default_rng(seed)
    #select n_airfoils (default 10) randomly from the training set
    pick = rng.choice(np.sort(train["airfoil"].unique()), n_airfoils, replace=False)
    #create the subset of the training data containing only the selected airfoils
    sub = train[train["airfoil"].isin(pick)]
    print(f"{n_airfoils} airfoils, {len(sub):,} rows: {sorted(pick)}")

    #run the standardization and convert to tensors on the "sub" subdataset
    sc = Standardizer().fit(sub)
    X, y = to_tensor(sc.transform_features(sub)), to_tensor(sc.transform_targets(sub))

    #set the random seed for reproducibility before building the model
    torch.manual_seed(seed)
    #build the MLP model and move it to the appropriate device (cuda or cpu)
    #here "hidden" is [256, 256, 256] hidden layer configuration
    model = build_mlp(MLP_PARAMS["hidden"]).to(DEVICE)
    #train the model on the overfitting subset
    history = train_plain(model, X, y, lr=MLP_PARAMS["lr"], weight_decay=0.0,
                          batch_size=batch_size, max_epochs=epochs, cosine=True,
                          log_every=50)
    #evaluate the model on the same overfitting subset
    m = evaluate(model, X, y, prefix="train_")
    per_target = [m[f"train_mse_{t}"] for t in TARGETS]

    #calculate the drop in training loss from the first to the last epoch
    drop = history[0] / history[-1]
    print(f"\ntrain loss {history[0]:.4f} -> {history[-1]:.2e}   ({drop:,.0f}x)")
    print("final MSE per target, z-units: "
          + "  ".join(f"{t} {v:.2e}" for t, v in zip(TARGETS, per_target)))
    if drop < 30:
        raise SystemExit("FAILED: under 30x -- the range where a linear model or an "
                         "activation-less stack lands. Check build_mlp before anything "
                         "else. More data will not help a network that cannot memorise.")
    print("PASSED -- it can memorise. Whatever v0 does on fold 0 is not a capacity bug.")


def gbm_fold_preds(test: pd.DataFrame, fold: int) -> dict[str, np.ndarray]:
    """Week 1's GBM predictions for these exact test rows, in their order.

    Same fold file, same airfoils, so the comparison is paired row for row --
    which is what makes a small difference between two models on one fold
    meaningful at all.
    """
    cols = ["airfoil", "re", "alpha", "fold"] + [f"{t}_pred" for t in TARGETS]
    # The GBM of the SAME data version -- comparing across versions would pair
    # rows from two different datasets.
    oof = pd.read_parquet(versioned("m3_oof", "parquet"), columns=cols)
    oof = oof[oof["fold"] == fold]
    m = test[["airfoil", "re", "alpha"]].merge(
        oof, on=["airfoil", "re", "alpha"], how="left", validate="one_to_one")
    assert len(m) == len(test) and m[cols[4:]].notna().all().all(), \
        "week-1 GBM OOF does not cover this fold's test rows"
    return {t: m[f"{t}_pred"].to_numpy() for t in TARGETS}


def run_fold(fold: int = 0, seed: int = SEED, hidden: list[int] | None = None,
             max_epochs: int | None = None) -> None:
    """v0 on one fold. Curves first, then numbers."""
    p = dict(MLP_PARAMS)
    if hidden is not None:
        p["hidden"] = hidden
    if max_epochs is not None:
        p["max_epochs"] = max_epochs
    # The stop metric is in the name, so the committed MSE-stopped fold-0 files
    # (tag fold0_s42) stay as history and nothing under the new rule overwrites them.
    tag = f"fold{fold}_s{seed}_{STOP_METRIC.removeprefix('val_')}"

    df = pd.read_parquet(DATASET)
    test = df[df["fold"] == fold]
    train, val = split_train_val(df[df["fold"] != fold])

    sc = Standardizer().fit(train)          # train, and no other frame
    X_tr, y_tr = to_tensor(sc.transform_features(train)), to_tensor(sc.transform_targets(train))
    X_val, y_val = to_tensor(sc.transform_features(val)), to_tensor(sc.transform_targets(val))
    X_te = to_tensor(sc.transform_features(test))

    # One seed, set BEFORE the model exists: controls init and batch order.
    torch.manual_seed(seed)
    model = build_mlp(p["hidden"]).to(DEVICE)
    n_par = sum(q.numel() for q in model.parameters())
    print(f"fold {fold}  seed {seed}  device {DEVICE}  hidden {p['hidden']}  "
          f"{n_par:,} parameters\ntrain {len(train):,}  val {len(val):,}  "
          f"test {len(test):,}\n")

    history = train_early_stopping(
        model, X_tr, y_tr, X_val, y_val,
        lr=p["lr"], weight_decay=p["weight_decay"], batch_size=p["batch_size"],
        max_epochs=p["max_epochs"], patience=p["patience"],
    )

    # ---- the restore check: the only thing that catches the state_dict trap
    best_epoch = _check_history(history, p["patience"], p["max_epochs"])
    best_val = float(history[STOP_METRIC].min())
    last_val = float(history[STOP_METRIC].iloc[-1])
    val_now = evaluate(model, X_val, y_val)[STOP_METRIC]
    print(f"\nstopping on {STOP_METRIC}:  best epoch {best_epoch}  {best_val:.6f}   "
          f"last epoch {len(history)}  {last_val:.6f}   after restore {val_now:.6f}")
    if best_epoch == len(history):
        print("warning: best epoch is the last one (max_epochs reached) -- "
              "the restore check below cannot tell right from wrong this run")
    if abs(val_now - best_val) > 1e-5 * best_val:
        mse_epoch = history.loc[history["val_loss"].idxmin()]
        if abs(val_now - last_val) <= 1e-5 * last_val:
            hint = " It matches the LAST epoch: state_dict() was saved by reference."
        elif abs(val_now - mse_epoch[STOP_METRIC]) <= 1e-5 * mse_epoch[STOP_METRIC]:
            hint = (f" It matches epoch {int(mse_epoch['epoch'])}, the best on val_loss: "
                    f"the trainer is still tracking val_loss, not {STOP_METRIC}.")
        else:
            hint = ""
        raise AssertionError(f"restore failed: {STOP_METRIC} after restore {val_now:.6f}, "
                             f"best logged {best_val:.6f}.{hint}")
    print("restore ok -- the model holds the best epoch's weights")

    # ---- curves, before any MAE
    RESULTS.mkdir(exist_ok=True)
    history.to_csv(versioned(f"m3_mlp_curves_{tag}", "csv"), index=False)
    plot_curves(history, best_epoch, FIGS / f"mlp_curves_{tag}.png")
    per_target_best = {t: int(history.loc[history[f"val_mae_{t}"].idxmin(), "epoch"])
                       for t in TARGETS}
    gap = history.loc[history["epoch"] == best_epoch].iloc[0]
    print(f"\nper-target validation minimum at epoch: {per_target_best}  "
          f"(val MAE; stopped on the mean: {best_epoch})")
    print(f"at the best epoch, MSE: train {gap['train_loss']:.4f}  val {gap['val_loss']:.4f}  "
          f"(val/train {gap['val_loss'] / gap['train_loss']:.1f}x)")
    print(f"{history['seconds'].iloc[-1]:.0f}s, "
          f"{1000 * history['seconds'].iloc[-1] / len(history):.0f} ms/epoch")
    print(f"curves: {versioned(f'm3_mlp_curves_{tag}', 'csv')}, "
          f"{FIGS / f'mlp_curves_{tag}.png'}  <- look at these first\n")

    # ---- numbers: floor / GBM / MLP on the same rows, same scorer
    y_hat = sc.inverse_transform_targets(predict(model, X_te))
    mlp = {t: y_hat[:, i] for i, t in enumerate(TARGETS)}
    floor = compute_floor(train, test)
    gbm = gbm_fold_preds(test, fold)

    table = pd.concat([metrics(test, floor, "floor"), metrics(test, gbm, "gbm"),
                       metrics(test, mlp, "mlp")], ignore_index=True)
    wide = table.pivot(index="target", columns="model", values="mae")[["floor", "gbm", "mlp"]]
    wide["floor/mlp"] = wide["floor"] / wide["mlp"]
    wide["mlp/gbm"] = wide["mlp"] / wide["gbm"]
    print(f"MAE, fold {fold} test rows (mlp/gbm < 1 means the MLP is better)\n"
          f"{wide.to_string()}\n")

    e = test[["re"]].assign(
        floor=np.abs(floor["cl"] - test["cl"].to_numpy()),
        gbm=np.abs(gbm["cl"] - test["cl"].to_numpy()),
        mlp=np.abs(mlp["cl"] - test["cl"].to_numpy()),
    )
    by_re = e.groupby("re")[["floor", "gbm", "mlp"]].mean()
    by_re["mlp/gbm"] = by_re["mlp"] / by_re["gbm"]
    print(f"cl MAE by Re\n{by_re.to_string()}\n")

    base = test[["airfoil", "re", "alpha", "cl"]]
    s_mlp = lift_curve_slopes(base.assign(cl_pred=mlp["cl"]))
    s_gbm = lift_curve_slopes(base.assign(cl_pred=gbm["cl"]))
    slopes = pd.DataFrame({
        "truth": s_mlp.groupby("re")["slope_true"].median(),
        "gbm": s_gbm.groupby("re")["slope_pred"].median(),
        "mlp": s_mlp.groupby("re")["slope_pred"].median(),
    })
    print(f"lift-curve slope, median per Re (the 1e5 row is the test: "
          f"~0.12 is this dataset, ~0.11 is thin-airfoil theory)\n{slopes.to_string()}")

    tail_diagnostics(test, val, sc, predict(model, X_val), mlp, gbm, tag)
    out = versioned(f"m3_mlp_{tag}", "md")
    out.write_text(
        f"# M3 Session C: MLP on fold {fold}, seed {seed}\n\n"
        f"- commit: `{git_hash()}`\n"
        f"- params: `{p}`, {n_par:,} parameters, device `{DEVICE}`\n"
        f"- stopping on `{STOP_METRIC}`; best epoch {best_epoch} of {len(history)}; "
        f"per-target val-MAE minima {per_target_best}\n"
        f"- curves: `{versioned(f'm3_mlp_curves_{tag}', 'csv').name}`, "
        f"`{(FIGS / f'mlp_curves_{tag}.png').relative_to(RESULTS)}`\n\n"
        f"## MAE\n\n{wide.to_markdown()}\n\n"
        f"## cl MAE by Re\n\n{by_re.to_markdown()}\n\n"
        f"## Lift-curve slope, median by Re\n\n{slopes.to_markdown()}\n"
    )
    print(f"\nwrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gates", action="store_true",
                    help="hidden=[] vs closed-form least squares, then exit")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--hidden", type=int, nargs="*", default=None,
                    help="layer widths; empty for linear. Default: MLP_PARAMS")
    ap.add_argument("--epochs", type=int, default=None,
                    help="override max_epochs")
    ap.add_argument("--overfit", action="store_true",
                    help="can v0 memorise 10 airfoils? then exit")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    if args.gates:
        run_gate(args.fold)
        return
    if args.overfit:
        run_overfit(seed=args.seed)
        return
    run_fold(args.fold, args.seed, args.hidden, args.epochs)


if __name__ == "__main__":
    main()