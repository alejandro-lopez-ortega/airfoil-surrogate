"""
The hyperparameter sweep. Validation only -- it never sees a test row.

M3 week 2, Session E. Every configuration trains on fold 0's train split and is
judged on fold 0's validation split: the same carve-out run_fold and the
harness use. The first thing after loading is dropping fold 0, and an
assertion checks it is gone. There is no test metric in this file because
there is no test data in this script.

    uv run scripts/sweep_mlp.py --round 1                              # capacity
    uv run scripts/sweep_mlp.py --round 2 --width 256 --lr 1e-3        # regularisation
    uv run scripts/sweep_mlp.py --round 3 --width 256 --lr 1e-3 --wd 1e-4
    uv run scripts/sweep_mlp.py --one --width 2048 --lr 1e-3              # a single config
    uv run scripts/sweep_mlp.py --replicate RUN_ID [RUN_ID ...] --seeds 0 1
    uv run scripts/sweep_mlp.py --show                                 # ranked, with the budget
    uv run scripts/sweep_mlp.py --plot RUN_ID [RUN_ID ...]             # val curves

THE ROUNDS (the checklist's, with Round 3 rewritten -- see below)
  1  capacity        width {64, 256, 1024} x lr {3e-4, 1e-3, 3e-3}; depth 3,
                     wd 1e-4, constant LR. 9 runs.
  2  regularisation  the best width; wd {0, 1e-4, 1e-3, 1e-2} x lr {L/3, L, 3L}. 12.
  3  depth, schedule depth {2, 5} at the best settings, and a plateau schedule
                     at depth 3. 3 runs.
  +  extension       when a round's winner sits on the edge of its grid, extend
                     that axis one step with --one (the checklist's rule).
  +  replication     the top three, two more seeds each. 6 runs.
                     Seed SD of val MAE is 2.7% on v2 (Fri 25 Sep, five seeds,
                     fold 0): with one seed per config, differences under ~5%
                     are noise. NOISE_BAND below.
  BUDGET: 30 training runs in total, counted by --show.

ROUND 3, REWRITTEN. The checklist offered "constant vs cosine". Cosine needs a
known end of training and early stopping's point is not knowing it: with
T_max = 500 and a stop near epoch 100, the LR has barely moved. The honest
schedule under early stopping is ReduceLROnPlateau: halve the LR when val MAE
stalls for 10 epochs (shorter than early stopping's 30, or it never fires).
It needs `plateau_patience` in train_early_stopping (your edit).

SELECTION. Rank by `val_mae_z` -- the stopping metric itself, the mean val MAE
over the three targets in z-units, which weights cl, log10_cd and cm equally
as the joint network is trained. Original-unit MAEs are recorded beside it.
Known, stated impurity (week-2 decision 7): fold 0's train+val contains
airfoils that are test in folds 1-4, so selection is not nested. At 30 runs
over a few knobs the bias is far below the noise bar.

THE OUTPUT CLAMP, MEASURED FOR FREE. Every run also scores its validation
predictions clipped to the training range of each target (cl, log10_cd, cm).
The clamp changes no training, so both columns come from the same model:
`*_c` is what the clamp would give. goe531 at 1e5 is why (MLP cd 1.24 where the
training maximum is 0.252). Decide the clamp on principle; these columns only
say what it costs or saves on validation.

Writes results/m3_mlp_sweep_<v>.csv (one row per run, appended, idempotent:
a run already in the file is skipped) and results/m3_mlp_sweep_curves_<v>.csv
(every epoch of every run). Plots to results/figs/<v>/sweep/.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch

from train_gbm import DATASET, TARGETS, git_hash, split_train_val
from train_mlp import (
    DEVICE,
    MLP_PARAMS,
    STOP_METRIC,
    Standardizer,
    _check_history,
    build_mlp,
    evaluate,
    predict,
    to_tensor,
    train_early_stopping,
)
from versions import FIGS, versioned

SWEEP = versioned("m3_mlp_sweep", "csv")
CURVES = versioned("m3_mlp_sweep_curves", "csv")
BUDGET = 30
PLATEAU_PATIENCE = 10
# 2 x the seed SD of val MAE on v2 (0.00269 on a mean of 0.0989, Fri 25 Sep).
# Two single-seed configs closer than this are not distinguishable.
NOISE_BAND = 0.05


def run_id(width: int, depth: int, lr: float, wd: float, schedule: str, seed: int) -> str:
    return f"w{width}_d{depth}_lr{lr:g}_wd{wd:g}_{schedule}_s{seed}"


def load_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_parquet(DATASET)
    df = df[df["fold"] != 0]                      # fold 0's test rows: gone, first thing
    assert (df["fold"] != 0).all()
    return split_train_val(df)                    # fold 0's train / val, as everywhere


class Context:
    """Everything that is the same for every configuration: fitted once."""

    def __init__(self) -> None:
        self.train, self.val = load_split()
        self.sc = Standardizer().fit(self.train)
        f, t = self.sc.transform_features, self.sc.transform_targets
        self.X_tr, self.y_tr = to_tensor(f(self.train)), to_tensor(t(self.train))
        self.X_val, self.y_val = to_tensor(f(self.val)), to_tensor(t(self.val))
        self.truth = self.val[TARGETS].to_numpy()
        # the clamp's bounds: the training range of each target, original units
        self.lo = self.train[TARGETS].min().to_numpy()
        self.hi = self.train[TARGETS].max().to_numpy()
        print(f"fold-0 train {len(self.train):,} rows / {self.train['airfoil'].nunique()} airfoils"
              f"   val {len(self.val):,} / {self.val['airfoil'].nunique()}   device {DEVICE}")


def val_metrics(y_hat: np.ndarray, truth: np.ndarray, suffix: str = "") -> dict:
    """Original units. cd from log10_cd."""
    i = {t: k for k, t in enumerate(TARGETS)}
    err = np.abs(y_hat - truth)
    cd_err = np.abs(10 ** y_hat[:, i["log10_cd"]] - 10 ** truth[:, i["log10_cd"]])
    return {f"cl_mae{suffix}": err[:, i["cl"]].mean(),
            f"cd_mae{suffix}": cd_err.mean(),
            f"cm_mae{suffix}": err[:, i["cm"]].mean(),
            f"log10_cd_mae{suffix}": err[:, i["log10_cd"]].mean(),
            f"cl_max{suffix}": err[:, i["cl"]].max(),
            f"cd_max{suffix}": cd_err.max()}


def run_one(ctx: Context, rnd: str, width: int, depth: int, lr: float, wd: float,
            schedule: str, seed: int) -> tuple[dict, pd.DataFrame]:
    rid = run_id(width, depth, lr, wd, schedule, seed)
    p = MLP_PARAMS
    torch.manual_seed(seed)                       # before the model exists
    model = build_mlp([width] * depth).to(DEVICE)
    t0 = time.perf_counter()
    history = train_early_stopping(
        model, ctx.X_tr, ctx.y_tr, ctx.X_val, ctx.y_val,
        lr=lr, weight_decay=wd, batch_size=p["batch_size"],
        max_epochs=p["max_epochs"], patience=p["patience"],
        plateau_patience=PLATEAU_PATIENCE if schedule == "plateau" else None,
        log_every=0,
    )
    best_epoch = _check_history(history, p["patience"], p["max_epochs"])
    best = history[STOP_METRIC].min()
    assert abs(evaluate(model, ctx.X_val, ctx.y_val)[STOP_METRIC] - best) <= 1e-5 * best, \
        "restore failed"

    y_hat = ctx.sc.inverse_transform_targets(predict(model, ctx.X_val)).astype(np.float64)
    row = {"run_id": rid, "round": rnd, "width": width, "depth": depth, "lr": lr,
           "wd": wd, "schedule": schedule, "seed": seed,
           "params": sum(q.numel() for q in model.parameters()),
           "best_epoch": best_epoch, "epochs": len(history),
           "val_mae_z": best,
           **val_metrics(y_hat, ctx.truth),
           **val_metrics(np.clip(y_hat, ctx.lo, ctx.hi), ctx.truth, "_c"),
           "seconds": time.perf_counter() - t0, "commit": git_hash()}
    return row, history.assign(run_id=rid)


def append(row: dict, history: pd.DataFrame) -> None:
    SWEEP.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(SWEEP, mode="a", header=not SWEEP.exists(), index=False)
    history.to_csv(CURVES, mode="a", header=not CURVES.exists(), index=False)


def done() -> set[str]:
    return set(pd.read_csv(SWEEP)["run_id"]) if SWEEP.exists() else set()


def grid(args) -> list[tuple]:
    """(round, width, depth, lr, wd, schedule, seed) for the requested round."""
    s = args.seed
    if args.one:
        if args.width is None or args.lr is None:
            raise SystemExit("--one needs --width and --lr (and optionally --depth, "
                             "--wd, --schedule)")
        wd = 1e-4 if args.wd is None else args.wd
        return [(args.label, args.width, args.depth, args.lr, wd, args.schedule, s)]
    if args.round == 1:
        return [("1", w, 3, lr, 1e-4, "constant", s)
                for w in (64, 256, 1024) for lr in (3e-4, 1e-3, 3e-3)]
    if args.round == 2:
        need(args, "width", "lr")
        return [("2", args.width, 3, lr, wd, "constant", s)
                for wd in (0.0, 1e-4, 1e-3, 1e-2) for lr in (args.lr / 3, args.lr, args.lr * 3)]
    if args.round == 3:
        need(args, "width", "lr", "wd")
        return [("3", args.width, 2, args.lr, args.wd, "constant", s),
                ("3", args.width, 5, args.lr, args.wd, "constant", s),
                ("3", args.width, 3, args.lr, args.wd, "plateau", s)]
    raise SystemExit(f"no round {args.round}")


def need(args, *names: str) -> None:
    missing = [n for n in names if getattr(args, n) is None]
    if missing:
        raise SystemExit(f"round {args.round} needs --{' --'.join(missing)} "
                         f"(the winners of the previous round)")


def replicate_grid(args) -> list[tuple]:
    sweep = pd.read_csv(SWEEP).set_index("run_id")
    out = []
    for rid in args.replicate:
        r = sweep.loc[rid]
        out += [("rep", int(r.width), int(r.depth), float(r.lr), float(r.wd), r.schedule, s)
                for s in args.seeds]
    return out


def show() -> None:
    if not SWEEP.exists():
        raise SystemExit(f"{SWEEP} does not exist yet")
    s = pd.read_csv(SWEEP)
    cfg = ["width", "depth", "lr", "wd", "schedule"]
    by_cfg = (s.groupby(cfg).agg(seeds=("seed", "size"), val_mae_z=("val_mae_z", "mean"),
                                 sd=("val_mae_z", "std"), cl_mae=("cl_mae", "mean"),
                                 cd_mae=("cd_mae", "mean"), cd_mae_c=("cd_mae_c", "mean"),
                                 cm_mae=("cm_mae", "mean"),
                                 cd_max=("cd_max", "max"), cd_max_c=("cd_max_c", "max"),
                                 best_epoch=("best_epoch", "median"),
                                 secs=("seconds", "mean"))
              .sort_values("val_mae_z").reset_index())
    pd.set_option("display.width", 220)
    print(by_cfg.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    top = by_cfg.iloc[0]["val_mae_z"]
    print(f"\n{len(s)} training runs of a {BUDGET}-run budget.   Best mean val_mae_z {top:.5f}; "
          f"anything within {NOISE_BAND:.0%} ({top * (1 + NOISE_BAND):.5f}) of it is not "
          f"distinguishable on one seed.")
    print("run_ids of the five best single runs (for --replicate / --plot):")
    print(s.nsmallest(5, "val_mae_z")[["run_id", "val_mae_z"]].to_string(index=False))


def plot(run_ids: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = pd.read_csv(CURVES)
    out = FIGS / "sweep"
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for rid in run_ids:
        h = c[c["run_id"] == rid]
        line, = ax.plot(h["epoch"], h[STOP_METRIC], lw=1, label=rid)
        b = h.loc[h[STOP_METRIC].idxmin()]
        ax.plot(b["epoch"], b[STOP_METRIC], "o", ms=4, color=line.get_color())
    ax.set(xlabel="epoch", ylabel=f"{STOP_METRIC} (z-units)", title="sweep: validation curves")
    ax.legend(fontsize=7)
    fig.tight_layout()
    path = out / ("curves_" + "__".join(r.split("_s")[0] for r in run_ids)[:120] + ".png")
    fig.savefig(path, dpi=120)
    print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int)
    ap.add_argument("--width", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--wd", type=float)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--one", action="store_true", help="run a single configuration")
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--schedule", choices=["constant", "plateau"], default="constant")
    ap.add_argument("--label", default="x", help="round label recorded for --one runs")
    ap.add_argument("--replicate", nargs="+", metavar="RUN_ID")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--plot", nargs="+", metavar="RUN_ID")
    args = ap.parse_args()

    if args.one and args.round:
        raise SystemExit("--one and --round are exclusive")
    if args.show:
        return show()
    if args.plot:
        return plot(args.plot)
    todo = replicate_grid(args) if args.replicate else grid(args)
    have = done()
    todo = [t for t in todo if run_id(*t[1:]) not in have]
    n_done = len(have)
    if n_done + len(todo) > BUDGET:
        print(f"WARNING: this takes the sweep to {n_done + len(todo)} runs, over the "
              f"{BUDGET}-run budget. Recorded either way; say why in NOTES.md.")
    if not todo:
        print("nothing to run -- every configuration is already in the sweep file")
        return show()

    ctx = Context()
    for k, (rnd, w, d, lr, wd, sched, seed) in enumerate(todo, 1):
        row, hist = run_one(ctx, rnd, w, d, lr, wd, sched, seed)
        append(row, hist)
        print(f"[{k}/{len(todo)}] {row['run_id']:<40} val_mae_z {row['val_mae_z']:.5f}  "
              f"cl {row['cl_mae']:.4f}  cd {row['cd_mae']:.5f}  best@{row['best_epoch']}"
              f"/{row['epochs']}  {row['seconds']:.0f}s")
    print()
    show()


if __name__ == "__main__":
    main()