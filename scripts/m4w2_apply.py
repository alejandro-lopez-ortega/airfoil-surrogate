"""
M4 week 2: the three code changes, applied as exact, checked text replacements.

    uv run python ~/m4w2_apply.py config     # Mon  parameters -> configs/train.toml
    uv run python ~/m4w2_apply.py bundle     # Tue  each fold's MLP saved to models/
    uv run python ~/m4w2_apply.py mlflow     # Thu  every run_cv.py call recorded in MLflow
    uv run python ~/m4w2_apply.py status     # which steps are in

Run it from the repo root, on a branch, with `git status --short` clean. Then
READ `git diff` before running the step's gate: the diff is the lesson, and the
gate is what says it changed no number.

Each step is all-or-nothing. Every piece of text it replaces must be found
exactly the expected number of times in your file, or the step stops, names
the text it could not find, and writes NOTHING. That happens if a script has
changed since the copies I read (the project's, uploaded 5 Oct). Bring me the
message and the lines around it.

Written against, and tested on, a stand-in of the repo: your scripts' code with
synthetic data of the same schema. After each step the stand-in's predictions
were unchanged to the last bit (linear, gbm, mlp, mlp_tuned), and the saved
mlp_tuned networks reloaded to their own predictions.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# ============================================================================
# new files
# ============================================================================
TRAIN_TOML = '''\
# Every training parameter, in one place (M4 week 2).
# scripts/train_config.py reads this file; the scripts hold no values of their own.
# A change here changes results: commit it with the run that used it.

[protocol]                      # shared by every model, so every comparison stays paired
data_version = "v2"             # which dataset: data/processed/m3_dataset_<v>.parquet
seed = 42                       # validation split, GBM random_state, MLP init and batch order
val_fraction = 0.2              # share of the training airfoils held out for early stopping
stop_metric = "val_mae"         # what MLP early stopping watches (decided 23 Sep)

[models.gbm]                    # LightGBM, near-default, never tuned
kind = "gbm"
early_stopping_rounds = 50
[models.gbm.params]
n_estimators = 20000
learning_rate = 0.05
num_leaves = 63
verbose = -1

[models.linear]                 # the floor plus a shift linear in the CST weights; nothing to set
kind = "linear"

[models.mlp]                    # v0, frozen 21 Sep -- never redefined
kind = "mlp"
[models.mlp.params]
hidden = [256, 256, 256]
lr = 1e-3
weight_decay = 1e-4
batch_size = 1024
max_epochs = 500
patience = 30

[models.mlp_tuned]              # the sweep's winner, 25 Sep -- the shipped model
kind = "mlp"
[models.mlp_tuned.params]
hidden = [1024, 1024, 1024, 1024, 1024]
lr = 1e-3
weight_decay = 1e-2
batch_size = 1024
max_epochs = 500
patience = 30

[models.mlp_tuned_clamp]        # the same network, predictions clipped to the training range
kind = "mlp"
clamp = true
params_of = "mlp_tuned"
'''

TRAIN_CONFIG_PY = '''\
"""
Every training parameter is read from configs/train.toml, here and nowhere else.

M4 week 2. Until now the values lived in three scripts (train_gbm.py,
train_mlp.py, versions.py) and the list of models in a fourth (run_cv.py).
They are now one file, which a run can log and a reader can diff. The scripts
keep their old names for the values (SEED, GBM_PARAMS, MLP_PARAMS, ...), so
nothing that imports those names changes.

    from train_config import PROTOCOL, MODELS, model_config

TOML rather than YAML: `tomllib` ships with Python, and PyYAML reads `lr: 1e-3`
as the string "1e-3" (it wants 1.0e-3). TOML reads 1e-3 as a float.

    uv run scripts/train_config.py            # print what the file resolves to
"""

from __future__ import annotations

import copy
import tomllib
from pathlib import Path

CONFIG_PATH = Path("configs/train.toml")      # relative to the repo root, like every path here

with CONFIG_PATH.open("rb") as _f:
    CONFIG = tomllib.load(_f)

PROTOCOL: dict = CONFIG["protocol"]           # shared by every model
MODELS: dict = CONFIG["models"]               # one table per --model name


def model_config(name: str) -> dict:
    """One model's table, ready to use: kind, params, clamp, and anything else
    the table sets. A copy, so a caller that edits it cannot change the next one.

    `params_of = "<other>"` borrows another model's params: two entries that
    must stay the same network (mlp_tuned, mlp_tuned_clamp) cannot drift apart.
    """
    if name not in MODELS:
        raise KeyError(f"no [models.{name}] in {CONFIG_PATH}; it has {sorted(MODELS)}")
    cfg = copy.deepcopy(MODELS[name])
    if "params_of" in cfg:
        assert "params" not in cfg, f"[models.{name}]: give params or params_of, not both"
        cfg["params"] = copy.deepcopy(MODELS[cfg["params_of"]]["params"])
    cfg.setdefault("params", {})
    cfg.setdefault("clamp", False)
    return cfg


if __name__ == "__main__":
    print(f"{CONFIG_PATH}\\nprotocol  {PROTOCOL}")
    for _name in MODELS:
        print(f"{_name:<16} {model_config(_name)}")
'''

COMPARE_OOF_PY = '''\
"""
Are two out-of-fold prediction files the same predictions?

    uv run scripts/compare_oof.py NEW OLD
    uv run scripts/compare_oof.py NEW OLD --trees NEW_DIAG OLD_DIAG     # the GBM
    uv run scripts/compare_oof.py NEW OLD --tol 0                       # exit 1 unless identical

M4 week 2. Every gate since M3 has asked this with a pasted block of Python;
this is that block, kept. NEW may hold only some of OLD's folds (a --folds
run): OLD is cut to the folds NEW has. Rows are matched on (airfoil, re, alpha),
never on position.

Prints, per target, the largest |difference| between the two files' predictions
and the two MAEs. What to expect:
  linear, any MLP   0.0 on the development machine (bit-reproducible)
  gbm               up to ~4e-3 on single rows, MAE equal to ~1e-6, and the
                    tree counts (--trees) identical: LightGBM is not bit-for-bit
                    from run to run (NOTES.md, 21 Sep)
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

KEY = ["airfoil", "re", "alpha"]
TARGETS = ["cl", "log10_cd", "cm"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("new")
    ap.add_argument("old")
    ap.add_argument("--trees", nargs=2, metavar=("NEW_DIAG", "OLD_DIAG"),
                    help="two GBM diag CSVs: are the tree counts per fold and target identical?")
    ap.add_argument("--tol", type=float, default=None,
                    help="exit 1 if any prediction differs by more than this")
    args = ap.parse_args()

    new, old = pd.read_parquet(args.new), pd.read_parquet(args.old)
    folds = sorted(int(f) for f in new["fold"].unique())
    old = old[old["fold"].isin(folds)]
    m = new.merge(old, on=KEY, suffixes=("_new", "_old"), validate="one_to_one")
    assert len(m) == len(new) == len(old), (
        f"row sets differ: {len(new):,} new, {len(old):,} old, {len(m):,} in common")

    print(f"{len(m):,} rows, folds {folds}")
    worst = 0.0
    for t in TARGETS:
        d = float(np.abs(m[f"{t}_pred_new"] - m[f"{t}_pred_old"]).max())
        mae_new = float(np.abs(m[f"{t}_pred_new"] - m[f"{t}_new"]).mean())
        mae_old = float(np.abs(m[f"{t}_pred_old"] - m[f"{t}_old"]).mean())
        print(f"  {t:<9} max |new - old| {d:.3e}    MAE new {mae_new:.6f}  old {mae_old:.6f}"
              f"  (diff {abs(mae_new - mae_old):.1e})")
        worst = max(worst, d)

    if args.trees:
        a, b = (pd.read_csv(p).groupby(["fold", "target"])["trees"].first() for p in args.trees)
        b = b[b.index.get_level_values("fold").isin(folds)]
        same = a.sort_index().equals(b.sort_index())
        print(f"  tree counts: {'identical' if same else 'DIFFERENT'} ({len(a)} fits)")
        if not same:
            print(pd.DataFrame({"new": a, "old": b}).to_string())

    if args.tol is not None and worst > args.tol:
        raise SystemExit(f"FAILED: predictions differ by up to {worst:.3e} (tolerance {args.tol:g})")


if __name__ == "__main__":
    main()
'''

CHECK_BUNDLES_PY = '''\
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
'''

SHOW_RUNS_PY = '''\
"""
Every recorded run_cv.py call, as a table in the terminal.

    uv run scripts/show_runs.py              # all runs, oldest first
    uv run scripts/show_runs.py --full       # only runs over all five folds

M4 week 2. The same records the MLflow UI shows:

    uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

cd_mae is in original units. `dirty` is True when the run started with
uncommitted changes, so its commit does not describe the code that ran.
"""

from __future__ import annotations

import argparse

import mlflow
import pandas as pd

from run_cv import TRACKING_URI
from versions import DATA_VERSION


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="only runs over all five folds")
    args = ap.parse_args()

    mlflow.set_tracking_uri(TRACKING_URI)
    r = mlflow.search_runs(experiment_names=[f"cv_{DATA_VERSION}"], order_by=["start_time"])
    if r.empty:
        raise SystemExit(f"no runs recorded in experiment cv_{DATA_VERSION} yet")
    want = {"tags.mlflow.runName": "run", "params.folds": "folds", "metrics.cl_mae": "cl_mae",
            "metrics.cd_mae": "cd_mae", "metrics.cm_mae": "cm_mae", "metrics.seconds": "seconds",
            "tags.mlflow.source.git.commit": "commit", "tags.git_dirty": "dirty", "status": "status"}
    t = r.reindex(columns=list(want)).rename(columns=want)
    t["commit"] = t["commit"].str[:7]
    if args.full:
        t = t[t["folds"] == "all"]
    pd.set_option("display.width", 200)
    print(t.to_string(index=False, float_format=lambda x: f"{x:.4g}"))


if __name__ == "__main__":
    main()
'''

# ============================================================================
# blocks of new code
# ============================================================================
REGISTRY = '''\
def make_fit_predict(name: str):
    """Turn [models.<name>] of configs/train.toml into the function the harness
    takes. A new experiment is a new table in that file, not new code here."""
    cfg = model_config(name)
    kind = cfg["kind"]
    if kind == "gbm":
        return partial(fit_predict_gbm,
                       params=dict(cfg["params"], random_state=PROTOCOL["seed"]),
                       early_stopping_rounds=cfg["early_stopping_rounds"])
    if kind == "linear":
        return fit_predict_linear
    if kind == "mlp":
        def fit_predict(train, val, test):
            # imported here so torch loads only when an MLP is asked for
            from train_mlp import fit_predict_mlp
            return fit_predict_mlp(train, val, test, seed=PROTOCOL["seed"],
                                   params=cfg["params"], clamp=cfg["clamp"])
        return fit_predict
    raise ValueError(f"[models.{name}]: kind {kind!r}; expected gbm, linear or mlp")


'''

BUNDLE = '''\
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


'''

TRACKING = '''\
# ----------------------------------------------------------------------------
# Tracking (M4 week 2). One MLflow run per call of this script: which code,
# which parameters, which data, what came out. The results of record stay
# where they were (results/ in git, models/ under DVC); MLflow is the index
# that says which run produced them.
# ----------------------------------------------------------------------------
TRACKING_URI = "sqlite:///mlflow.db"      # run records here, logged files in ./mlruns/ -- both gitignored


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def md5(path) -> str:
    """The same hash DVC records for a file, so the two can be compared."""
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def headline(oof: pd.DataFrame) -> dict[str, float]:
    """The README table's numbers: MAE per target, plus cd in original units."""
    out = {f"{t}_mae": float(np.abs(oof[f"{t}_pred"] - oof[t]).mean()) for t in TARGETS}
    out["cd_mae"] = float(np.abs(10 ** oof["log10_cd_pred"] - 10 ** oof["log10_cd"]).mean())
    return out


def log_start(args, cfg: dict, dirty: bool, out: Path) -> None:
    """What is known before training: parameters, code state, data."""
    extra = {k: v for k, v in cfg.items() if k not in ("kind", "clamp", "params", "params_of")}
    mlflow.log_params({
        "model": args.model, "kind": cfg["kind"], "clamp": cfg["clamp"],
        "folds": "all" if args.folds is None else " ".join(map(str, sorted(args.folds))),
        **extra, **cfg["params"], **PROTOCOL,
    })
    # MLflow records the commit itself (tag mlflow.source.git.commit). It does
    # not record whether the working tree matched that commit, so we do.
    mlflow.set_tags({"git_dirty": dirty, "dataset": str(DATASET),
                     "dataset_md5": md5(DATASET), "oof": str(out)})


def log_results(oof: pd.DataFrame, diag, out: Path, diag_out: Path, model_dir, seconds: float) -> None:
    """What is known after: the headline numbers, the per-fold view, the curves."""
    mlflow.log_metrics({**headline(oof), "rows": len(oof), "seconds": seconds})
    per_fold = np.abs(oof["cl_pred"] - oof["cl"]).groupby(oof["fold"]).mean()
    for fold, v in per_fold.items():
        mlflow.log_metric("fold_cl_mae", float(v), step=int(fold))

    if diag is not None and "epoch" in diag.columns:      # an MLP: one training curve per fold
        for r in diag.itertuples():
            mlflow.log_metric(f"fold{r.fold}/val_mae", r.val_mae, step=r.epoch)
            mlflow.log_metric(f"fold{r.fold}/train_loss", r.train_loss, step=r.epoch)
        best = diag.loc[diag.groupby("fold")["val_mae"].idxmin()]
        for r in best.itertuples():
            mlflow.log_metric("best_epoch", r.epoch, step=r.fold)
    if diag is not None and "trees" in diag.columns:      # the GBM: trees kept, per target and fold
        for (fold, target), n in diag.groupby(["fold", "target"])["trees"].first().items():
            mlflow.log_metric(f"trees_{target}", int(n), step=int(fold))

    mlflow.set_tag("oof_md5", md5(out))
    if model_dir is not None:
        mlflow.set_tag("models", str(model_dir))
    mlflow.log_artifact(str(CONFIG_PATH))
    if diag is not None:
        mlflow.log_artifact(str(diag_out))


'''

MAIN = '''\
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), default="gbm")
    ap.add_argument("--folds", type=int, nargs="+", default=None,
                    help="subset of folds, for a smoke test; default all five")
    ap.add_argument("--out", type=Path, default=None,
                    help="OOF parquet; default depends on --model")
    ap.add_argument("--diag-out", type=Path, default=None)
    ap.add_argument("--save-models", action="store_true",
                    help="keep each fold's fitted model in models/<model>_<v>/ (MLPs only)")
    args = ap.parse_args()

    if args.folds is not None and sorted(args.folds) == list(range(N_FOLDS)):
        args.folds = None   # all five, by another name

    out, diag_out = default_paths(args.model, args.folds)
    if args.out is not None:
        out = args.out
        diag_out = args.diag_out or out.with_suffix(".diag.csv")
    elif args.diag_out is not None:
        diag_out = args.diag_out

    cfg = model_config(args.model)
    model_dir = None
    if args.save_models:
        if cfg["kind"] != "mlp":
            ap.error("--save-models: only the MLPs know how to save themselves so far")
        model_dir = Path("models") / f"{args.model}_{DATA_VERSION}"

    # Asked BEFORE this run writes anything: does HEAD describe the code about to run?
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    if dirty:
        print("WARNING: uncommitted changes -- the commit recorded for this run "
              "does not describe the code that ran (tag git_dirty)\\n")

    df = pd.read_parquet(DATASET)
    print(f"{args.model}   {len(df):,} rows  {df['airfoil'].nunique()} airfoils  "
          f"commit {git_hash()}\\n")

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(f"cv_{DATA_VERSION}")
    run_name = args.model
    if args.folds is not None:
        run_name += "_folds" + "".join(map(str, sorted(args.folds)))
    with mlflow.start_run(run_name=run_name):
        log_start(args, cfg, dirty, out)
        t0 = time.perf_counter()

        oof, diag = run_cv(df, make_fit_predict(args.model), args.folds, model_dir)
        seconds = time.perf_counter() - t0
        if model_dir is not None:
            print(f"saved {len(list(model_dir.glob('fold*.pt')))} model file(s) in {model_dir}/")

        out.parent.mkdir(parents=True, exist_ok=True)
        oof.to_parquet(out, index=False)
        print(f"wrote {out}  ({len(oof):,} rows)")
        if diag is not None:
            diag.to_csv(diag_out, index=False)
            print(f"wrote {diag_out}")

        summarize(oof, args.model)
        log_results(oof, diag, out, diag_out, model_dir, seconds)


'''


# ============================================================================
# the engine: every edit checked against every file before anything is written
# ============================================================================
class Stop(Exception):
    pass


class Files:
    def __init__(self) -> None:
        self.text: dict[str, str] = {}
        self.new: dict[str, str] = {}

    def get(self, f: str) -> str:
        if f not in self.text:
            p = Path(f)
            if not p.exists():
                raise Stop(f"{f} not found. Run this from the repo root.")
            self.text[f] = p.read_text()
        return self.text[f]

    def sub(self, f: str, old: str, new: str, *, regex: bool = False, n: int = 1) -> None:
        """Replace `old` with `new` in f; `old` must occur exactly n times."""
        s = self.get(f)
        if regex:
            found = len(re.findall(old, s, flags=re.M))
        else:
            found = s.count(old)
        if found != n:
            raise Stop(f"{f}: expected this text {n} time(s), found it {found} time(s):\n"
                       f"------\n{old}\n------")
        if regex:
            self.text[f] = re.sub(old, lambda m: new, s, flags=re.M)
        else:
            self.text[f] = s.replace(old, new)

    def before(self, f: str, anchor: str, block: str) -> None:
        """Insert `block` just before the single line that starts with `anchor`."""
        self.sub(f, anchor, block + anchor)

    def between(self, f: str, start: str, end: str, block: str) -> None:
        """Replace everything from the line `start` up to (not including) `end`."""
        s = self.get(f)
        if s.count(start) != 1 or s.count(end) != 1 or s.index(start) > s.index(end):
            raise Stop(f"{f}: expected exactly one\n    {start}\nfollowed by exactly one\n    {end}")
        self.text[f] = s[:s.index(start)] + block + s[s.index(end):]

    def create(self, f: str, content: str) -> None:
        if Path(f).exists() and Path(f).read_text() != content:
            raise Stop(f"{f} already exists with different content; move it away first.")
        self.new[f] = content

    def write(self) -> None:
        for f, s in {**self.text, **self.new}.items():
            Path(f).parent.mkdir(parents=True, exist_ok=True)
            Path(f).write_text(s)
            print(f"  wrote {f}")


def has(f: str, text: str) -> bool:
    return Path(f).exists() and text in Path(f).read_text()


# ============================================================================
# step 1: config
# ============================================================================
def step_config(F: Files) -> None:
    F.create("configs/train.toml", TRAIN_TOML)
    F.create("scripts/train_config.py", TRAIN_CONFIG_PY)
    F.create("scripts/compare_oof.py", COMPARE_OOF_PY)

    f = "scripts/versions.py"
    F.sub(f, 'DATA_VERSION = "v2"\n',
          'from train_config import PROTOCOL\n\nDATA_VERSION = PROTOCOL["data_version"]\n')

    f = "scripts/train_gbm.py"
    F.sub(f, r"^from versions import DATA_VERSION, DATASET, RESULTS, versioned.*$",
          "from versions import DATA_VERSION, DATASET, RESULTS, versioned  # noqa: F401\n"
          "from train_config import PROTOCOL, model_config", regex=True)
    F.sub(f, "VAL_FRACTION = 0.2\n", 'VAL_FRACTION = PROTOCOL["val_fraction"]\n')
    F.sub(f, "SEED = 42\n", 'SEED = PROTOCOL["seed"]\n')
    F.sub(f, r"^GBM_PARAMS = dict\(\n(?:.*\n)*?\)\nEARLY_STOPPING_ROUNDS = 50\n",
          '_GBM = model_config("gbm")\n'
          'GBM_PARAMS = dict(_GBM["params"], random_state=SEED)\n'
          'EARLY_STOPPING_ROUNDS = _GBM["early_stopping_rounds"]\n', regex=True)

    f = "scripts/train_mlp.py"
    F.sub(f, r"^from versions import FIGS, versioned.*$",
          "from versions import FIGS, versioned  # noqa: E402\n"
          "from train_config import PROTOCOL, model_config  # noqa: E402", regex=True)
    F.sub(f, r"^MLP_PARAMS = dict\(\n(?:.*\n)*?\)\n", 'MLP_PARAMS = model_config("mlp")["params"]\n', regex=True)
    F.sub(f, "MLP_TUNED = dict(MLP_PARAMS, hidden=[1024] * 5, weight_decay=1e-2)\n",
          'MLP_TUNED = model_config("mlp_tuned")["params"]\n')
    F.sub(f, 'STOP_METRIC = "val_mae"\n', 'STOP_METRIC = PROTOCOL["stop_metric"]\n')

    f = "scripts/run_cv.py"
    F.sub(f, "import argparse\n", "import argparse\nfrom functools import partial\n")
    F.sub(f, "from versions import versioned\n",
          "from versions import versioned\nfrom train_config import MODELS, PROTOCOL, model_config\n")
    F.sub(f, "def fit_predict_gbm(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):\n",
          "def fit_predict_gbm(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame,\n"
          "                    params: dict = GBM_PARAMS,\n"
          "                    early_stopping_rounds: int = EARLY_STOPPING_ROUNDS):\n")
    F.sub(f, "lgb.LGBMRegressor(**GBM_PARAMS)", "lgb.LGBMRegressor(**params)")
    F.sub(f, "lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)",
          "lgb.early_stopping(early_stopping_rounds, verbose=False)")
    # the three MLP adapters and the MODELS dict -> one function driven by the config
    F.between(f, "def fit_predict_mlp(train, val, test):\n", "def default_paths(", REGISTRY)
    F.sub(f, "run_cv(df, MODELS[args.model], args.folds)", "run_cv(df, make_fit_predict(args.model), args.folds)")


# ============================================================================
# step 2: bundle
# ============================================================================
def step_bundle(F: Files) -> None:
    if not has("scripts/run_cv.py", "def make_fit_predict("):
        raise Stop("the `config` step is not in yet; run that first.")
    F.create("scripts/check_bundles.py", CHECK_BUNDLES_PY)

    f = "scripts/train_mlp.py"
    F.sub(f, "\nimport numpy as np\n", "\nfrom pathlib import Path\n\nimport numpy as np\n")
    F.sub(f, "from versions import FIGS, versioned", "from versions import DATA_VERSION, FIGS, versioned")
    F.sub(f, "clamp: bool = False) -> tuple[dict[str, np.ndarray], pd.DataFrame]:",
          "clamp: bool = False, save_to=None) -> tuple[dict[str, np.ndarray], pd.DataFrame]:")
    F.before(f, "    # z-units -> original units, then one 1-D array per target.\n",
             "    if save_to is not None:                 # after the restore: the best epoch's weights\n"
             '        save_bundle(f"{save_to}.pt", model, sc, p, train)\n\n')
    F.before(f, "def fit_predict_mlp(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame,\n", BUNDLE)

    f = "scripts/cv_harness.py"
    F.sub(f, "import time\n", "import time\nfrom pathlib import Path\n")
    F.sub(f, r"def run_fold\(df: pd\.DataFrame, fold: int,\s*fit_predict: FitPredict\) -> ",
          "def run_fold(df: pd.DataFrame, fold: int, fit_predict: FitPredict,\n"
          "             model_dir: Optional[Path] = None) -> ", regex=True)
    F.sub(f, "    preds, diag = fit_predict(train, val, test)\n",
          "    if model_dir is None:\n"
          "        preds, diag = fit_predict(train, val, test)\n"
          "    else:\n"
          "        # the model saves itself; only the file name tells it which fold this is\n"
          '        preds, diag = fit_predict(train, val, test, save_to=Path(model_dir) / f"fold{fold}")\n')
    F.sub(f, r"def run_cv\(df: pd\.DataFrame, fit_predict: FitPredict,\s*"
             r"folds: Optional\[list\[int\]\] = None\) -> ",
          "def run_cv(df: pd.DataFrame, fit_predict: FitPredict,\n"
          "           folds: Optional[list[int]] = None,\n"
          "           model_dir: Optional[Path] = None) -> ", regex=True)
    F.sub(f, "oof, diag = run_fold(df, fold, fit_predict)", "oof, diag = run_fold(df, fold, fit_predict, model_dir)")

    f = "scripts/run_cv.py"
    F.sub(f, "from versions import versioned\n", "from versions import DATA_VERSION, versioned\n")
    F.sub(f, "        def fit_predict(train, val, test):\n", "        def fit_predict(train, val, test, save_to=None):\n")
    F.sub(f, 'params=cfg["params"], clamp=cfg["clamp"])\n',
          'params=cfg["params"], clamp=cfg["clamp"], save_to=save_to)\n')
    F.sub(f, '    ap.add_argument("--diag-out", type=Path, default=None)\n',
          '    ap.add_argument("--diag-out", type=Path, default=None)\n'
          '    ap.add_argument("--save-models", action="store_true",\n'
          '                    help="keep each fold\'s fitted model in models/<model>_<v>/ (MLPs only)")\n')
    F.sub(f, "    oof, diag = run_cv(df, make_fit_predict(args.model), args.folds)\n",
          "    model_dir = None\n"
          "    if args.save_models:\n"
          '        if model_config(args.model)["kind"] != "mlp":\n'
          '            ap.error("--save-models: only the MLPs know how to save themselves so far")\n'
          '        model_dir = Path("models") / f"{args.model}_{DATA_VERSION}"\n'
          "\n"
          "    oof, diag = run_cv(df, make_fit_predict(args.model), args.folds, model_dir)\n"
          "    if model_dir is not None:\n"
          "        print(f\"saved {len(list(model_dir.glob('fold*.pt')))} model file(s) in {model_dir}/\")\n")


# ============================================================================
# step 3: mlflow
# ============================================================================
def step_mlflow(F: Files) -> None:
    f = "scripts/run_cv.py"
    if not has(f, "--save-models"):
        raise Stop("the `bundle` step is not in yet; run that first.")
    F.create("scripts/show_runs.py", SHOW_RUNS_PY)
    F.sub(f, "import argparse\n", "import argparse\nimport hashlib\nimport subprocess\nimport time\n")
    F.sub(f, "\nimport lightgbm as lgb\n", "\nimport lightgbm as lgb\nimport mlflow\n")
    F.sub(f, "from train_config import MODELS, PROTOCOL, model_config\n",
          "from train_config import CONFIG_PATH, MODELS, PROTOCOL, model_config\n")
    F.between(f, "def main() -> None:\n", 'if __name__ == "__main__":', TRACKING + MAIN)

    g = ".gitignore"
    s = F.get(g)
    add = [line for line in ("mlflow.db", "mlruns/") if line not in s.split()]
    if add:
        F.text[g] = s.rstrip("\n") + "\n\n# MLflow's local store (M4 week 2): an index of runs, rebuilt by rerunning\n" \
            + "\n".join(add) + "\n"


STEPS = {
    "config": (step_config, ("scripts/run_cv.py", "def make_fit_predict(")),
    "bundle": (step_bundle, ("scripts/train_mlp.py", "def save_bundle(")),
    "mlflow": (step_mlflow, ("scripts/run_cv.py", "mlflow.start_run(")),
}


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in (*STEPS, "status"):
        raise SystemExit(__doc__)
    if not Path("scripts/run_cv.py").exists():
        raise SystemExit("scripts/run_cv.py not found: run this from the repo root.")
    if sys.argv[1] == "status":
        for name, (_, (f, marker)) in STEPS.items():
            print(f"  {name:<8} {'applied' if has(f, marker) else 'not applied'}")
        return
    name = sys.argv[1]
    step, (f, marker) = STEPS[name]
    if has(f, marker):
        raise SystemExit(f"`{name}` is already applied ({marker!r} is in {f}). Nothing done.")
    F = Files()
    try:
        step(F)
    except Stop as e:
        raise SystemExit(f"STOPPED, nothing written.\n{e}")
    F.write()
    print(f"`{name}` applied. Now: git diff, then the step's gate.")


if __name__ == "__main__":
    main()
