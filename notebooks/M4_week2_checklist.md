# M4 — Week 2 of 3: the config, the saved model, the run record
**Window:** Mon 12 Oct → Sun 18 Oct 2026
**Milestone due:** Sun 25 Oct. Tag `m4`.
**This week's goal:** Every training parameter is read from one file. Every `run_cv.py` call is recorded in MLflow with its commit, parameters and data hash. The shipped model's five fold networks are saved under DVC and reload to their own predictions. Gate: `mlp_tuned` retrained from the config reproduces the committed predictions exactly, and the MLflow table matches the README table.
**Format:** ACTION → EXPECTED RESULT. Do not proceed past a failed gate.
**This week's constraint:** 9 to 10 hours. Four weeknights at 1 h, Friday 16 Oct as the block (off, by my count: 2 Oct → 16 Oct → 30 Oct), the weekend for the course. Course week 2 is already done, so no course videos on weeknights.

---

## Where you are

- **Week 1 closed Thu 8 Oct**, three days early: `data/` under DVC with a local remote; a clean clone rebuilt the dataset and retrained linear and `mlp_tuned` fold 0 to max |Δ| = 0.0; merged to `main`.
- **Course:** weeks 1 and 2 of 3 done. Week 3 is 17 videos, 128 minutes, with one graded assignment of about 20 minutes and an optional one on scoping (Coursera's listing of the same course). DeepLearning.AI's page also lists a final project; I can't see its size.
- **Shipped model:** `mlp_tuned` (raw, no clamp): cl 0.034 · cd 0.00191 · cm 0.0045, five-fold, data v2.
- **The three gaps this week closes** (last week's work list):
  1. Parameters live in code: `train_gbm.py`, `train_mlp.py`, `versions.py`, and the model list in `run_cv.py`.
  2. A predictions file doesn't know which commit, parameters or data produced it.
  3. No trained model is saved. `fit_predict_mlp` returns predictions and discards the network.
- **M4's definition of done:** dataset under DVC ✔ · config-driven training · experiments tracked · a clean clone reproduces the M3 metrics (shown last week for linear and one of the shipped model's five folds) · pytest and ruff in GitHub Actions.

## What changed since last Monday's outline

1. **The course is a week ahead**, so course week 3 moves to this weekend. M4 week 3 then keeps all of its ~7 hours for tests, CI and the tag.
2. **MLflow is learned from its own quickstart, not the Zoomcamp videos.** The Zoomcamp module's only version note is about MLflow 2.9; today's install is 3.17. In 3.x the default store is a SQLite file rather than a folder, and the model registry's stages are deprecated. The videos are optional (see Wednesday).
3. **The code changes come as a script.** I have the project's copies of your scripts (uploaded 5 Oct), not the repo, so I can't hand you edited files. `m4w2_apply.py` makes each change as a checked text replacement instead; you read the diff.

## The week at a glance

| Day | Time | What | Gate |
|---|---|---|---|
| Mon 12 | 1 h | `config`: every parameter read from `configs/train.toml` | values identical; linear and `mlp_tuned` fold 0 reproduce exactly; GBM tree counts identical |
| Tue 13 | 1 h | `bundle`: each fold's network saved with its standardiser | fold 0 reloads to its own predictions, max \|Δ\| = 0 |
| Wed 14 | 1 h | MLflow in a throwaway folder | three runs compared in the UI |
| Thu 15 | 1 h | `mlflow`: every `run_cv.py` call recorded | two recorded runs, numbers unchanged |
| Fri 16 | ~3 h | all four models from the config, recorded; five fold models under DVC; README, NOTES, merge | every prediction reproduces; MLflow table = README table; models reload from a clean clone |
| Sat/Sun | ~2 h | course week 3, the data videos and the graded assignment | — |

## Five decisions built into this plan

Veto any of them before Monday's step; after that they're in the code.

1. **One config file, in TOML: `configs/train.toml`.** A `[protocol]` table (data version, seed, validation fraction, stopping metric) shared by every model, and one `[models.<name>]` table per `--model` name. TOML because Python reads it with no new dependency, and because PyYAML reads `lr: 1e-3` as the string `'1e-3'` (checked here on PyYAML 6.0.3); TOML reads it as a float.
2. **The old names survive.** `SEED`, `VAL_FRACTION`, `GBM_PARAMS`, `MLP_PARAMS`, `MLP_TUNED`, `STOP_METRIC` and `DATA_VERSION` still exist; they are read from the file instead of written in the script. So `sweep_mlp.py`, `compare_models.py` and everything else that imports them is untouched.
3. **The saved model is a plain torch file, not an MLflow model.** One file holds the weights, the standardiser's four vectors, the feature list and the training range of each target. M5's container can load it with torch alone.
4. **The five fold models are saved, not one final model.** They are the networks whose predictions are committed, so a reload can be checked to the last bit. Which model M5 serves (one fold's, the average of the five, or a refit on every airfoil) is M5's first decision. The five also give an average and a spread, which are two of your parked ideas (seed ensemble, confidence signal).
5. **Three stores, three jobs.** Git holds code, the config and the small results. DVC holds data and models. MLflow holds the index of runs: a local `mlflow.db` and `mlruns/`, both gitignored. If the index is lost, rerunning rebuilds it.

## The script: `m4w2_apply.py`

- [ ] **Put it in your WSL home.** It is attached to the chat where this checklist was made (Sun 11 Oct). → `ls ~/m4w2_apply.py` lists it.
  ```bash
  cp /mnt/c/Users/<you>/Downloads/m4w2_apply.py ~/
  ```
- It has three steps: `config`, `bundle`, `mlflow`. Run each from the repo root. `status` says which are in.
- **Each step is all-or-nothing.** Every piece of text it replaces must be in your file exactly the expected number of times. If not, it prints `STOPPED, nothing written.` and the text it couldn't find. That means your file differs from my copy: it changed after 5 Oct, or I copied a line wrongly. Send me the message and the lines around it.
- **Read `git diff` after each step, before its gate.** The diff is where you learn what changed; the gate says it changed no number.
- **What I tested.** A stand-in of the repo: the code of your `versions`, `train_gbm`, `train_mlp`, `cv_harness` and `run_cv` scripts, copied by hand from the project with the long docstrings cut, and synthetic data in the dataset's schema (150 airfoils). Python 3.14.6, torch 2.14.1 on CPU, LightGBM 4.7.0, MLflow 3.17.0, DVC 3.67.1. After every step all four models' predictions equalled the pre-edit ones, max |Δ| = 0.0, and the five saved `mlp_tuned` networks reloaded in a fresh process, and from a clean clone after `dvc pull`, to max |Δ| = 0.0. I then ran this checklist's own command blocks for Monday, Tuesday, Thursday and Friday's block 1 in order on a fresh copy; every gate passed.
- **What I couldn't test.** Your actual files, your GPU, and torch 2.13.

---

## Mon 12 Oct — parameters out of the code (1 h)

- [ ] **Branch, clean.** → `git status --short` prints nothing.
  ```bash
  cd ~/airfoil-surrogate && git switch main && git pull && git switch -c m4-tracking
  ```
- [ ] **Record today's values**, before anything moves. → `saved 8 values`
  ```bash
  mkdir -p /tmp/m4w2
  cat > /tmp/m4w2/params.py <<'EOF'
  import json, sys
  sys.path.insert(0, "scripts")
  import train_gbm as g, train_mlp as m, versions as v
  now = json.loads(json.dumps(dict(
      seed=g.SEED, val_fraction=g.VAL_FRACTION, gbm=g.GBM_PARAMS, early_stopping=g.EARLY_STOPPING_ROUNDS,
      mlp=m.MLP_PARAMS, mlp_tuned=m.MLP_TUNED, stop_metric=m.STOP_METRIC, data_version=v.DATA_VERSION)))
  if sys.argv[1] == "save":
      json.dump(now, open("/tmp/m4w2/params_before.json", "w")); print("saved", len(now), "values")
  else:
      print("identical" if now == json.load(open("/tmp/m4w2/params_before.json")) else f"DIFFERENT: {now}")
  EOF
  uv run python /tmp/m4w2/params.py save
  ```
- [ ] **Apply the step.** → seven `wrote` lines, then `` `config` applied. ``
  ```bash
  uv run python ~/m4w2_apply.py config
  ```
  New: `configs/train.toml`, `scripts/train_config.py`, `scripts/compare_oof.py`. Changed: `versions.py`, `train_gbm.py`, `train_mlp.py`, `run_cv.py`.
- [ ] **Read `git diff`, and `cat configs/train.toml`.** On my copy the diff is `4 files changed, 40 insertions(+), 49 deletions(-)`. Look for:
  - `train_gbm.py` and `train_mlp.py`: each literal value replaced by a lookup in `PROTOCOL` or `model_config(...)`.
  - `run_cv.py`: the three MLP adapters and the `MODELS` dict replaced by one function, `make_fit_predict`, which builds a model from its table in the config. `fit_predict_gbm` now takes its parameters as arguments.
  - `versions.py`: `DATA_VERSION` now comes from `[protocol] data_version`.
- [ ] **See what the file resolves to.** → the protocol line and five models; `mlp_tuned_clamp` shows the same `params` as `mlp_tuned`.
  ```bash
  uv run scripts/train_config.py
  ```
- [ ] **GATE 1a: the values are the ones you recorded.** → `identical`
  ```bash
  uv run python /tmp/m4w2/params.py check
  ```
- [ ] **GATE 1b: the predictions are the committed ones.** `compare_oof.py` is last week's pasted comparison, kept as a script.
  ```bash
  uv run scripts/run_cv.py --model linear --out /tmp/m4w2/linear.parquet
  uv run scripts/compare_oof.py /tmp/m4w2/linear.parquet results/m3_oof_linear_v2.parquet

  uv run scripts/run_cv.py --model mlp_tuned --folds 0 --out /tmp/m4w2/tuned0.parquet
  uv run scripts/compare_oof.py /tmp/m4w2/tuned0.parquet results/m3_oof_mlp_tuned_v2.parquet --tol 0

  uv run scripts/run_cv.py --model gbm --out /tmp/m4w2/gbm.parquet
  uv run scripts/compare_oof.py /tmp/m4w2/gbm.parquet results/m3_oof_v2.parquet \
      --trees /tmp/m4w2/gbm.diag.csv results/m3_gain_v2.csv
  ```
  → Linear and `mlp_tuned`: `max |new - old| 0.000e+00` on all three targets (linear may show ~1e-12). `mlp_tuned` reports `59,407 rows, folds [0]`.
  → GBM: `tree counts: identical (15 fits)` and each MAE `diff` at or below ~1e-6. Its `max |new - old|` can reach ~4e-3 on single rows: that is LightGBM's run-to-run variation (NOTES, 21 Sep), not a failure.
  If `results/m3_gain_v2.csv` isn't in the repo, drop the `--trees` part; the MAE lines are then the gate.
- [ ] **Commit.**
  ```bash
  git add -A && git commit -m "m4: parameters in configs/train.toml; run_cv builds its models from it"
  ```
- [ ] **Show that the file is in charge.** Only after the commit: the `git checkout` below can't restore a file git doesn't have yet. When I ran these in the other order on the stand-in, the changed value stayed in the file and was committed.
  → first line shows `'hidden': [8]`, second shows `'hidden': [256, 256, 256]`, and `git status --short` prints nothing.
  ```bash
  sed -i 's/^hidden = \[256, 256, 256\]/hidden = [8]/' configs/train.toml
  uv run scripts/train_config.py | grep "^mlp "
  git checkout configs/train.toml
  uv run scripts/train_config.py | grep "^mlp "
  git status --short
  ```

**One caution the config creates.** A new experiment is now a five-line table and `--model <name>`. But `run_cv.py` scores on the test folds, so a new table run through it is a look at test data. New ideas still go through `sweep_mlp.py` on validation first.

## Tue 13 Oct — the saved model (1 h)

- [ ] **Write a guess in `NOTES.md` before running.** A network trained on the GPU, reloaded and run on the CPU: how far will its predictions be from the GPU's? Mine: not zero, largest difference on cl between 1e-7 and 1e-5, from float32 rounding through five 1024-wide layers. My record on predictions in this project is poor, so yours counts as much.
- [ ] **Keep the models folder out of git.** DVC takes it on Friday.
  ```bash
  echo "/models" >> .gitignore
  ```
- [ ] **Apply the step.** → four `wrote` lines, then `` `bundle` applied. ``
  ```bash
  uv run python ~/m4w2_apply.py bundle
  ```
- [ ] **Read `git diff`.** On my copy: `4 files changed, 93 insertions(+), 11 deletions(-)` (one of the four is `.gitignore`), plus the new `scripts/check_bundles.py`. Look for:
  - `train_mlp.py`: three new functions. `save_bundle` writes one file per network; `load_bundle` reads it and refuses a file whose feature list differs from the code's; `predict_bundle` goes from a data frame to predictions in original units.
  - `fit_predict_mlp` gains `save_to`, used after the best epoch's weights are restored.
  - `cv_harness.py`: `run_fold` and `run_cv` pass a `model_dir` through. The model still isn't told its fold; only the file name carries it.
  - `run_cv.py`: a `--save-models` flag, MLPs only.
- [ ] **Train fold 0 of the shipped model and keep it.** → `saved 1 model file(s) in models/mlp_tuned_v2/`, and `fold0.pt` is about 16.9 MB (4.2 million float32 weights).
  ```bash
  uv run scripts/run_cv.py --model mlp_tuned --folds 0 --save-models --out /tmp/m4w2/tuned0.parquet
  ls -la models/mlp_tuned_v2
  ```
- [ ] **GATE 2a: saving changed no prediction.** → three lines of `0.000e+00`.
  ```bash
  uv run scripts/compare_oof.py /tmp/m4w2/tuned0.parquet results/m3_oof_mlp_tuned_v2.parquet --tol 0
  ```
- [ ] **GATE 2b: the file, loaded in a fresh process, gives the committed predictions.** → one `fold 0` line, then `worst 0.000e+00`.
  ```bash
  uv run scripts/check_bundles.py models/mlp_tuned_v2 results/m3_oof_mlp_tuned_v2.parquet
  ```
  Nothing is retrained here. The script loads `fold0.pt`, predicts fold 0's rows from the dataset, and compares with the predictions committed at M3.
- [ ] **The same file on the CPU.** → a small number that is not zero. Write it in `NOTES.md` beside your guess: it is the tolerance M5's serving test will need.
  ```bash
  uv run scripts/check_bundles.py models/mlp_tuned_v2 results/m3_oof_mlp_tuned_v2.parquet --device cpu
  ```
- [ ] **Commit.** → `git status --short` prints nothing (`models/` is ignored).
  ```bash
  git add -A && git commit -m "m4: each fold's MLP saved as a bundle; check_bundles"
  ```

**Three traps the bundle is built around**, the same kind as September's `state_dict()` reference:
1. **Weights without the standardiser are not a model.** They map z-scores to z-scores. The four vectors travel in the same file.
2. **`torch.load` refuses numpy arrays by default** (`weights_only=True`, since torch 2.6). Tested here: a bundle holding one numpy array fails with `UnpicklingError`. So the standardiser's statistics are stored as tensors.
3. **A file saved from the GPU doesn't load on a machine without one**, unless the weights are moved to the CPU before saving or `map_location` is given on loading. The bundle does both, because M5's container will have no GPU.

## Wed 14 Oct — MLflow in a throwaway folder (1 h)

Nothing here touches the repo. I ran this sequence on MLflow 3.17.0 under Python 3.14; the expected lines are what it printed.

- [ ] **Read the quickstart first** (10 min): [MLflow Tracking Quickstart](https://mlflow.org/docs/latest/ml/tracking/quickstart/). It uses scikit-learn autologging; you'll log by hand, which is the part that carries over to `run_cv.py`.
- [ ] **A scratch project with MLflow.** → `mlflow 3.17.0`, or a later 3.x.
  ```bash
  mkdir -p ~/scratch/mlflow-try && cd ~/scratch/mlflow-try
  git init -q . && uv init -q . && uv add mlflow
  uv run python -c "import mlflow; print('mlflow', mlflow.__version__)"
  ```
- [ ] **One pretend training run, recorded.** The loss curve is made up; the five MLflow calls are real.
  ```bash
  cat > try_mlflow.py <<'EOF'
  """One pretend training run, recorded. The loss curve is made up; the MLflow calls are real."""
  import argparse
  import math
  from pathlib import Path

  import mlflow

  ap = argparse.ArgumentParser()
  ap.add_argument("--lr", type=float, default=1e-3)
  args = ap.parse_args()

  mlflow.set_tracking_uri("sqlite:///mlflow.db")       # where the run records go
  mlflow.set_experiment("try")                         # a named group of runs

  with mlflow.start_run(run_name=f"lr{args.lr:g}"):
      mlflow.log_params({"lr": args.lr, "hidden": [256, 256, 256], "weight_decay": 1e-4})
      mlflow.set_tags({"data_version": "v2", "note": "throwaway"})
      best = float("inf")
      for epoch in range(1, 41):
          val = 0.08 + 0.5 * math.exp(-epoch * args.lr * 100) + args.lr * (2 + math.sin(epoch))
          best = min(best, val)
          mlflow.log_metric("val_mae", val, step=epoch)        # one point of the curve
      mlflow.log_metric("best_val_mae", best)                  # one number for the table
      Path("summary.txt").write_text(f"lr {args.lr:g}: best val_mae {best:.4f}\n")
      mlflow.log_artifact("summary.txt")                       # any file worth keeping
      print(f"lr {args.lr:g}   best val_mae {best:.4f}")
  EOF
  printf 'mlflow.db\nmlruns/\nsummary.txt\n' >> .gitignore
  git add -A && git commit -qm "start"
  for lr in 1e-3 3e-3 1e-2; do uv run try_mlflow.py --lr $lr; done
  ```
  → `best val_mae 0.0919`, `0.0830`, `0.0900`. The first run also prints three `INFO` lines while MLflow creates its database.
- [ ] **See where it went.** → `mlflow.db` (the records) and `mlruns/` (the logged files, one `summary.txt` per run).
  ```bash
  ls && find mlruns -type f
  ```
- [ ] **Look at the three runs in the browser.** → the experiment `try` with three runs, their `lr` and `best_val_mae`; select all three and compare the `val_mae` curves.
  ```bash
  uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
  ```
  Open `http://localhost:5000` in the Windows browser; here the server took about ten seconds to answer. `Ctrl-C` stops it. I can't see the page layout from here, so find the compare view yourself.
- [ ] **The same table in the terminal.** → three rows, best first: `lr0.003`, `lr0.01`, `lr0.001`, each with the same seven-character commit.
  ```bash
  uv run python - <<'EOF'
  import mlflow
  mlflow.set_tracking_uri("sqlite:///mlflow.db")
  r = mlflow.search_runs(experiment_names=["try"], order_by=["metrics.best_val_mae"])
  r["commit"] = r["tags.mlflow.source.git.commit"].str[:7]
  print(r[["tags.mlflow.runName", "params.lr", "metrics.best_val_mae", "commit"]].to_string(index=False))
  EOF
  ```
- [ ] **Find what MLflow does not record.** → the fourth run shows the same commit as the other three, although the code that ran was different.
  ```bash
  echo "# an uncommitted edit" >> try_mlflow.py
  uv run try_mlflow.py --lr 3e-3
  ```
  Then rerun the table. MLflow records the commit, not whether the working tree matched it. That is why Thursday's step adds a `git_dirty` tag of its own.
- [ ] *Optional, if the hour has room:* MLOps Zoomcamp module 2, videos 2.1 to 2.3 ([module page](https://github.com/DataTalksClub/mlops-zoomcamp/tree/main/02-experiment-tracking)). They show the same workflow on an older MLflow, so the screens and some calls differ. I couldn't see their lengths. Skip 2.5 and 2.6 (model registry, remote servers): parked below.

## Thu 15 Oct — MLflow in the repo (1 h)

- [ ] **Add MLflow to the project and check what else moved.** → the `grep` prints nothing: the lock file only gained packages. In my test project it added 652 lines and changed none.
  ```bash
  cd ~/airfoil-surrogate && git status --short          # expect: nothing
  uv add mlflow
  git diff uv.lock | grep '^-' | grep -v '^---'
  git add -A && git commit -m "m4: add mlflow"
  ```
  If the `grep` prints lines, an existing package changed version. Read which; the next step says whether it mattered.
- [ ] **Show the new environment moved no number.** → `0.000e+00` on both (linear may show ~1e-12).
  ```bash
  uv run scripts/run_cv.py --model linear --out /tmp/m4w2/linear.parquet
  uv run scripts/compare_oof.py /tmp/m4w2/linear.parquet results/m3_oof_linear_v2.parquet
  uv run scripts/run_cv.py --model mlp_tuned --folds 0 --out /tmp/m4w2/tuned0.parquet
  uv run scripts/compare_oof.py /tmp/m4w2/tuned0.parquet results/m3_oof_mlp_tuned_v2.parquet --tol 0
  ```
- [ ] **Apply the step.** → three `wrote` lines (`run_cv.py`, `.gitignore`, `show_runs.py`), then `` `mlflow` applied. ``
  ```bash
  uv run python ~/m4w2_apply.py mlflow
  ```
- [ ] **Read `git diff`.** On my copy: `2 files changed, 107 insertions(+), 16 deletions(-)`. `main()` is replaced whole, and part of the diff is its old body moved under `with mlflow.start_run(...)`. The new parts:
  - `log_start`: before training, the model's table and the protocol as parameters; tags for `git_dirty`, the dataset's path and md5, and where the predictions go.
  - `log_results`: after training, the headline MAEs (cd in original units too), cl MAE per fold, each fold's training curve for an MLP or tree counts for the GBM, and the config file and diagnostics as logged files.
  - `git_dirty` is read before the run writes anything.
  - `.gitignore` gains `mlflow.db` and `mlruns/`.
- [ ] **Commit, so the tree is clean, then two recorded runs.** → no `WARNING: uncommitted changes` line; both comparisons `0.000e+00` as before.
  ```bash
  git add -A && git commit -m "m4: every run_cv.py call recorded in MLflow"
  uv run scripts/run_cv.py --model linear --out /tmp/m4w2/linear.parquet
  uv run scripts/run_cv.py --model mlp_tuned --folds 0 --out /tmp/m4w2/tuned0.parquet
  uv run scripts/compare_oof.py /tmp/m4w2/tuned0.parquet results/m3_oof_mlp_tuned_v2.parquet --tol 0
  ```
- [ ] **Look at them.** → two rows, `linear` and `mlp_tuned_folds0`, `dirty` False, both `FINISHED`.
  ```bash
  uv run scripts/show_runs.py
  uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
  ```
  In the browser, open experiment `cv_v2`, then the `mlp_tuned_folds0` run: its parameters are the `[models.mlp_tuned]` table, and `fold0/val_mae` is the curve early stopping watched.

**Three things to know about the store.**
- `mlflow.db` is created in the folder you run from. Always run from the repo root, as with every other path in the repo.
- The database stores the absolute path of `mlruns/`. If you move or rename the repo folder, old runs keep their numbers but lose the links to their logged files.
- MLflow 3 sends anonymous usage telemetry by default; I saw it try to reach `config.mlflow-telemetry.io` here. `export MLFLOW_DISABLE_TELEMETRY=true` in `~/.bashrc` turns it off. Your call.

## Fri 16 Oct — the week's gate (block, ~3 h)

Start from a clean tree: `git status --short` prints nothing.

**Block 1: everything from the config, recorded (1 h, mostly waiting).**

- [ ] **All four models, all five folds.** → four runs, none with the `WARNING: uncommitted changes` line; the last prints `saved 5 model file(s) in models/mlp_tuned_v2/`.
  ```bash
  for m in linear gbm mlp; do uv run scripts/run_cv.py --model $m --out /tmp/m4w2/$m.parquet; done
  uv run scripts/run_cv.py --model mlp_tuned --save-models --out /tmp/m4w2/mlp_tuned.parquet
  ```
  Note how long `mlp_tuned` takes; I still don't know. This run replaces Tuesday's `fold0.pt` with one trained from a clean commit.
- [ ] **GATE 3a: every prediction is the committed one.** → linear, `mlp` and `mlp_tuned`: `0.000e+00` on all three targets over `295,326 rows`. GBM: `tree counts: identical (15 fits)`, MAE `diff` at or below ~1e-6.
  ```bash
  uv run scripts/compare_oof.py /tmp/m4w2/linear.parquet    results/m3_oof_linear_v2.parquet
  uv run scripts/compare_oof.py /tmp/m4w2/mlp.parquet       results/m3_oof_mlp_v2.parquet --tol 0
  uv run scripts/compare_oof.py /tmp/m4w2/mlp_tuned.parquet results/m3_oof_mlp_tuned_v2.parquet --tol 0
  uv run scripts/compare_oof.py /tmp/m4w2/gbm.parquet       results/m3_oof_v2.parquet \
      --trees /tmp/m4w2/gbm.diag.csv results/m3_gain_v2.csv
  ```
- [ ] **GATE 3b: all five saved networks reload to their predictions.** → five `fold` lines, then `worst 0.000e+00`.
  ```bash
  uv run scripts/check_bundles.py models/mlp_tuned_v2 results/m3_oof_mlp_tuned_v2.parquet
  ```
- [ ] **GATE 3c: the MLflow table is the README table.** → five rows, all `dirty` False and `FINISHED`. `linear` appears twice, Thursday's run and today's, with the same numbers:

  | run | cl_mae | cd_mae | cm_mae |
  |---|---|---|---|
  | linear | 0.085 | 0.00592 | 0.0132 |
  | gbm | 0.061 | 0.00330 | 0.0106 |
  | mlp | 0.040 | 0.00250 | 0.0054 |
  | mlp_tuned | 0.034 | 0.00191 | 0.0045 |

  ```bash
  uv run scripts/show_runs.py --full
  ```
  These are the README's figures. The script prints four significant digits, so expect one more digit than shown here; they should round to these.
- [ ] **If a number isn't what the gate says**, bring it to me before changing anything. Zero became ~1e-6: something that was deterministic no longer is. Zero became ~1e-2: a different training run, so a parameter or the data changed.

**Block 2: the models under DVC (30 min).**

- [ ] **Add, commit, push.** → `dvc add` prints only `git add models.dvc`; then `Cache and remote 'localstore' are in sync.` The five files are about 85 MB.
  ```bash
  dvc add models
  git add models.dvc && git commit -m "m4: mlp_tuned's five fold models under DVC"
  dvc push && dvc status -c
  git push -u origin m4-tracking
  ```
- [ ] **GATE 3d: a clean clone gets the models back, and they still work.** → `dvc pull` prints `A` lines for `data/raw/`, `data/processed/` and `models/`; `check_bundles` ends `worst 0.000e+00`. The clone has no `mlflow.db`, and doesn't need one.
  ```bash
  rm -rf /tmp/airfoil-clean
  git clone -b m4-tracking "$(git remote get-url origin)" /tmp/airfoil-clean && cd /tmp/airfoil-clean
  uv sync && dvc pull
  uv run scripts/check_bundles.py models/mlp_tuned_v2 results/m3_oof_mlp_tuned_v2.parquet
  cd ~/airfoil-surrogate
  ```
  This is what M5 starts from: a clone, a pull, and a model that predicts without being retrained.

**Block 3: write it down, merge (1 h).**

- [ ] **README, six edits.** → committed.
  1. The M4 row: in progress; data and models under DVC; parameters in `configs/train.toml`; runs recorded in MLflow.
  2. *Data*: `dvc pull` now brings `models/` as well.
  3. *Reproducing*, the M3 block: on the `run_cv.py` line, replace `# also: linear, mlp, mlp_tuned, mlp_tuned_clamp` with `# any [models.<name>] table of configs/train.toml`. Under it add:
     ```bash
     uv run scripts/run_cv.py --model mlp_tuned --save-models    # also writes models/mlp_tuned_v2/fold<k>.pt
     uv run scripts/check_bundles.py models/mlp_tuned_v2 results/m3_oof_mlp_tuned_v2.parquet
     uv run scripts/show_runs.py                                 # every run_cv.py call, from MLflow
     uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
     ```
  4. *Layout*: `configs/` now also holds `train.toml`, every training parameter. Add `models/` (fitted networks, one per fold, versioned with DVC) and a line for `mlflow.db` and `mlruns/` (MLflow's local index of runs, gitignored).
  5. *Environment*: MLflow 3.x.
  6. The sentence "The dataset version lives in one place, `scripts/versions.py`" becomes: in `configs/train.toml`, `[protocol] data_version`.
- [ ] **Two docstrings the script left alone.** `versions.py` still says the version is changed by editing `DATA_VERSION`; `run_cv.py` still lists the models. Point both at `configs/train.toml`.
- [ ] **`NOTES.md`, one entry.** What moved into the config and the names that survived; the bundle's contents and the three traps; the CPU-against-GPU number beside your guess and mine; how long `mlp_tuned` took for five folds; the MLflow table as printed; decision 4 above, left open for M5.
- [ ] **Merge.** → `main` pushed, branch deleted.
  ```bash
  git add -A && git commit -m "m4w2: README and notes for the config, the bundles and MLflow"
  git switch main && git merge --no-ff m4-tracking -m "m4: config-driven training, runs in MLflow, fold models under DVC"
  dvc status && git push
  git branch -d m4-tracking && git push origin --delete m4-tracking
  ```

## Sat 17 / Sun 18 Oct — course week 3 (~2 h)

Titles and lengths are Coursera's listing of the same course; DeepLearning.AI's may differ slightly.

- [ ] **Sat: the first seven videos, 59 min**, from *Why is data definition hard?* to *Raising HLP*. Label consistency and human-level performance. Your labels come from a solver, so the nearest thing in your project is XFOIL disagreeing with itself: the path-dependent convergence flag, and the low-Re oscillation.
- [ ] **Sun: the next four, 33 min**: *Obtaining data · Data pipelines · Meta-data, data provenance and lineage · Balanced train/dev/test splits*. Then the graded assignment, about 20 minutes.
  - *Data pipelines* is why the bundle carries its standardiser: the same preprocessing in training and in serving.
  - *Meta-data, data provenance and lineage* is this week's work in ten minutes: what the MLflow run, the DVC hash and the commit record between them.
- The five scoping videos (34 min) are marked optional, and the final project is next week's question.

---

## If a day drops

- **Wednesday goes first.** The rehearsal is practice; Thursday's step works without it. Read Thursday's diff more slowly instead.
- **Tuesday or Thursday dropping** moves that step to the front of Friday. The block has room for one of them, not both.
- **Friday's gate does not move.** If Friday shrinks, the clean-clone check and the README move to the weekend, and the course moves to next week.

## If you're ahead

- Course week 3's scoping videos.
- `uv add --dev pytest`, and `uv run ruff check --statistics`, if last week didn't get to them. Week 3 starts there.
- Zoomcamp videos 2.4 and 2.5, to know what a model registry is before deciding you don't need one.

## Week 3 in outline, and one decision it needs

- Shared functions into the package: `split_train_val`, `compute_floor`, `git_hash`, `lift_curve_slopes`, and now `train_config.py` and the bundle functions.
- pytest around the gates that exist: `build_dataset.py --check`, `make_folds.py --check`, `fit_cst.py --gates`, `train_mlp.py --gates`, and this week's three (`params.py`, `compare_oof.py`, `check_bundles.py`).
- ruff, GitHub Actions, one documented command that reproduces M3, tag `m4`. One thing ruff will flag in `train_early_stopping`: the `"seconds"` and `"best"` keys are written twice in the per-epoch row. Harmless; delete the repeated line.
- **The decision.** GitHub's runner can't `dvc pull` from a folder on your machine. Either CI runs only the tests that need no data (the config, a bundle round trip on a small synthetic frame, the least-squares gate on synthetic data, ruff) and the data-dependent gates stay local behind a pytest marker; or DVC gets a real remote now. I'd take the first and leave the remote for M6. Decide by Monday.

## Parked — not this week

- **Which model M5 serves.** Decision 4.
- **MLflow's model registry.** One model and one developer; the README table does that job.
- **A shared or backed-up MLflow store.** Local for now; rerunning rebuilds it.
- **Saving the GBM.** `--save-models` refuses anything but an MLP. LightGBM's own `save_model` when it's needed.
- **`sweep_mlp.py`'s grids and seed** stay in its code: they are the record of a finished sweep, not parameters of a model.
- **`mlp_tuned_clamp`** isn't in Friday's gate: it is the same network with its outputs clipped.
- **Depth > 5.** The config makes it a five-line experiment, which is the reason to be careful (Monday's caution).
- **From earlier weeks, unchanged:** the α-frame fix; `results/*.parquet` to DVC; a public DVC remote; DVC pipelines; the cause of LightGBM's run-to-run variation; validation membership by per-airfoil hash; the confidence signal, seed ensemble and residual learning; the code license in the README.

## What to bring me

- Any `STOPPED` message from the script, word for word, with the lines of your file around the text it names.
- How long `mlp_tuned` takes: fold 0, and all five.
- The `--device cpu` number.
- Friday's `show_runs.py --full` table.
- What the week took in hours. Last week's figure too, and how long the quizzes were, if you remember.
- Your answer on the CI decision.

## Things I can't see from here

1. Your scripts as they are today. Mine are the project's copies from 5 Oct.
2. Whether `results/m3_gain_v2.csv` is committed (Monday's and Friday's `--trees` check needs it).
3. Whether Friday 16 Oct is off.
4. How long `mlp_tuned` trains on the 5090.
5. Whether `uv add mlflow` changes the version of any package already in your lock file. It didn't in my test project.
6. The MLflow UI's layout in 3.17, the Zoomcamp videos' lengths, and the size of the course's final project.
