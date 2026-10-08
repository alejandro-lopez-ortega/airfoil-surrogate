# M4 — Week 1 of 3: the data under version control
**Window:** Mon 5 Oct → Sun 11 Oct 2026
**Milestone due:** Sun 25 Oct. Tag `m4`.
**This week's goal:** A fresh clone plus `dvc pull` can rebuild the dataset and retrain from it: the linear baseline and the shipped model's fold 0 come out identical to the committed predictions. Course week 1 done with both quizzes, one book chapter read.
**Format:** ACTION → EXPECTED RESULT. Do not proceed past a failed gate.
**This week's constraint:** about 7 hours. Four weeknights at 1 h, the weekend at ~3 h, and no Friday block: by my count your Fridays off run 2 Oct → 16 Oct → 30 Oct, so 9 Oct is a work day. If that's wrong, do the weekend block on Friday.

*Revised Mon 5 Oct after reading the scripts, README and NOTES in the project. The repo is further along than the first version of this plan assumed.*

---

## Where you are

- **M3 closed last week**, ahead of the 4 Oct date. Tag `m3` is out.
- **Shipped model:** `mlp_tuned` (raw, no clamp). 5-fold airfoil-grouped out-of-fold error on data v2: **cl 0.034 · cd 0.00191 · cm 0.0045** (`results/m3_models_v2.md`, written by `compare_models.py`).
- **What a clean clone has today:** code, `configs/` (manifests, folds), `uv.lock`, and `results/` including the eight predictions files. So every report already regenerates. You showed it today: `analyze_cv.py` on `mlp_tuned` changed one line, the commit stamp.
- **What it lacks:** all of `data/`, which is gitignored. A clean clone can retrain nothing and can't rebuild the dataset without building XFOIL, downloading UIUC and running the sweeps. **This is the gap DVC closes, and the only thing this week puts under it.**
- **Known tolerance:** the MLP is bit-reproducible on your machine. LightGBM reproduces its tree counts exactly and its errors to about 1e-6.
- **M4's definition of done** (August plan): dataset under DVC · experiments tracked · config-driven training · a clean clone reproduces the M3 metrics · pytest and ruff in GitHub Actions.

## What replaces the specialization

The four-course DeepLearning.AI specialization is gone. Its first course survives on its own, and the tools the other three covered are learned in your repo with free material. Checked 5 Oct:

| For | Resource | Cost | When |
|---|---|---|---|
| Concepts | **Machine Learning in Production**, Andrew Ng, DeepLearning.AI. 41 videos in 3 weeks; page updated 11 May 2026. [Course](https://www.deeplearning.ai/courses/machine-learning-in-production) | Covered by your Pro membership, graded assignments and certificate included | One course week per M4 week |
| Reference | **Machine Learning in Production: From Models to Products**, Christian Kästner (CMU), MIT Press 2025. [Book, free online](https://mlip-cmu.github.io/book/) | Free | Ch. 24 this week; ch. 17 (pipeline quality) in week 3 |
| Data versioning | **DVC "Get Started"**, the tool's own guide. [Guide](https://doc.dvc.org/start) | Free | This week |
| Experiment tracking | **MLOps Zoomcamp, module 2** (MLflow), DataTalks.Club. Self-paced; no live cohort and no certificate in 2026. [Course](https://github.com/DataTalksClub/mlops-zoomcamp) · [videos](https://www.youtube.com/playlist?list=PL3MmuxUbc_hIhxl5Ji8t4O6lPAOpHaCLR) | Free | Week 2 |
| Tests and CI | **MLOps Zoomcamp, module 6** (pytest and GitHub Actions parts only) and **Made With ML, "Testing"**, Goku Mohandas, 2023. [Lesson](https://madewithml.com/courses/mlops/testing/) | Free | Week 3 |

**About the certificate.** One still exists, and with Pro it costs you time only: the course above gives a certificate for passing its five graded assignments. Take each one the same night as its videos; week 1 has two. Skip the ungraded labs, because your repo is the lab. I've assumed about 15 minutes per graded quiz and can't see their real length, or the size of the "Final Project" listed in course week 3. If they run long, the quiz waits and the repo doesn't: the certificate has no deadline inside M4.

**Optional.** DVC has its own free course with a certificate ([learn.dvc.org](https://learn.dvc.org/), 7 modules, 72 lessons). It needs an account, so I couldn't see the lessons or how old they are.

## M4 in three weeks

| Week | Hours | Course | Repo | Gate |
|---|---|---|---|---|
| **1 · 5–11 Oct** | ~7 | Week 1: lifecycle and deployment (76 min), 2 quizzes | `data/` under DVC | Clean clone + `dvc pull` → dataset rebuilds, linear and `mlp_tuned` fold 0 retrain identically |
| **2 · 12–18 Oct** | ~10 (Friday 16 off) | Week 2: modeling and error analysis (107 min) | Parameters out of the code into one config; each run logged to MLflow; the trained model saved | `mlp_tuned` retrained from the config, logged, within tolerance |
| **3 · 19–25 Oct** | ~7 | Week 3: data definition | Shared functions into the package; pytest around your existing gates; ruff; GitHub Actions | CI green; one documented command reproduces M3; tag `m4` |

One new tool per week, each tried in a throwaway folder on a weeknight before it touches the repo. Week 3 is the tightest.

---

## Mon 5 Oct — start the course (1 h)

- [ ] **Put back the report you regenerated today.** → `git status --short` prints nothing.
  ```bash
  git checkout results/m3_mlp_tuned_v2.md
  ```
- [ ] **Enroll** and watch course week 1, first five videos, 43 min: *Welcome · Steps of an ML Project · Case study: speech recognition · Course outline · Key challenges*.
- [ ] **Graded quiz 1**, on the project lifecycle. It should unlock after the first four videos. → Passed.

## Tue 6 Oct — finish course week 1, four commands (1 h)

- [ ] Last three videos, 33 min: *Deployment patterns · Monitoring · Pipeline monitoring*.
- [ ] **Graded quiz 2**, on deployment. → Passed. Course week 1 done.
- [ ] **Four commands, output pasted to me** (10 min). No table to build: the README already says what lives where.
  ```bash
  cat .gitignore
  ls data && du -sh data/raw data/processed results
  ls -la data/processed
  git count-objects -vH
  ```
  I'll answer with which `.gitignore` case you're in (see Saturday) and whether anything in `data/processed` is scratch to delete before it gets versioned.

## Wed 7 Oct — read one chapter (1 h)

- [ ] **Kästner, chapter 24, "Versioning, Provenance, and Reproducibility."** About 8,000 words, 40 minutes. [Chapter](https://mlip-cmu.github.io/book/24-versioning-provenance-and-reproducibility.html)
- [ ] **Three answers in `NOTES.md`:**
  1. For each of code, data, model weights and environment: where is its version recorded today? (Expect: a git commit; a manifest in `configs/` and a `_v2` in a filename, with the files themselves outside git; nowhere, because no weights are saved; `uv.lock`.)
  2. Today's diff changed a report's commit from `eb553d2` to `116b886` while the predictions stayed the same. Which commit trained `mlp_tuned`, and where is that written?
  3. The chapter says bit-for-bit identical retraining is rarely the right goal. You have it for the MLP and not for LightGBM. What should M4's gate be for each?

## Thu 8 Oct — DVC in a throwaway folder (1 h)

Nothing here touches the repo. The folder mirrors yours: two data folders, both gitignored. I ran this sequence on DVC 3.67.1; the expected lines are what it printed.

- [ ] **Install.** → `dvc version` prints 3.x.
  ```bash
  uv tool install dvc && dvc version
  ```
  Install it as a tool, not into the project: a plain `pip install dvc` failed here on a dependency build, and the tool install worked.
- [ ] **Track two ignored folders, push.** → `4 files pushed`.
  ```bash
  mkdir -p ~/scratch/dvc-try && cd ~/scratch/dvc-try && git init -q .
  mkdir -p data/raw data/processed
  echo "0.0 0.0" > data/raw/a1.dat
  head -c 200000 /dev/urandom > data/processed/dataset.parquet
  printf 'data/raw/\ndata/processed/\n' > .gitignore
  git add .gitignore && git commit -qm "start"
  dvc init -q && git commit -qm "dvc init"
  dvc add data/raw data/processed
  git add data/raw.dvc data/processed.dvc && git commit -qm "data under dvc"
  cat data/processed.dvc       # a hash, a size, a file count: all git stores for the folder
  mkdir -p ~/scratch/dvc-store && dvc remote add -d localstore ~/scratch/dvc-store
  git add .dvc/config && git commit -qm "dvc remote"
  dvc push
  ```
- [ ] **Clone it and get the data back.** → `Data and pipelines are up to date.`
  ```bash
  cd ~/scratch && git clone -q dvc-try dvc-clone && cd dvc-clone
  ls data                      # expect: processed.dvc  raw.dvc  and nothing else
  dvc pull                     # expect: A data/processed/ · A data/raw/
  dvc status
  ```
- [ ] **Change one file and go back.** → Size reads 200000 after the first checkout, 201000 after the second.
  ```bash
  cd ~/scratch/dvc-try && head -c 1000 /dev/urandom >> data/processed/dataset.parquet
  dvc data status --granular   # expect: modified: data/processed/dataset.parquet
  dvc add data/processed && git commit -qam "dataset changed" && dvc push
  git checkout HEAD~1 data/processed.dvc && dvc checkout && ls -l data/processed
  git checkout HEAD data/processed.dvc && dvc checkout && ls -l data/processed
  ```
  That last pair is what DVC is for. The next time the data changes, the old version is one checkout away and git records which one each commit used.

## Fri 9 Oct — work day, nothing planned

## Sat 10 / Sun 11 Oct — the real repo (~2 h of work, 1 h of slack)

**Block 1: `data/` under DVC (45 min).** On a branch.

- [ ] **Initialise and add.** → `data/raw.dvc` and `data/processed.dvc` exist.
  ```bash
  cd ~/airfoil-surrogate && git status --short     # expect: nothing
  git switch -c m4-dvc
  dvc init && git commit -m "m4: dvc init"
  dvc add data/raw data/processed
  git add data/raw.dvc data/processed.dvc
  ```
  If it stops with `bad DVC file name 'data/raw.dvc' is git-ignored`, your `.gitignore` ignores all of `data/` rather than the two folders. Tuesday's output tells us beforehand, and I'll give you the replacement lines.
- [ ] **Remote, commit, push.** → `Cache and remote 'localstore' are in sync.`
  ```bash
  mkdir -p ~/dvc-store/airfoil-surrogate          # outside the repo, on the Linux side of WSL
  dvc remote add -d localstore ~/dvc-store/airfoil-surrogate
  git add .dvc/config
  git commit -m "m4: data/raw and data/processed under DVC; local remote"
  dvc push && dvc status -c
  git push -u origin m4-dvc
  ```

**GATE: the clean clone (45 min).** Each step uses data that only DVC can have supplied.

- [ ] **Clone, sync, pull.** → `Data and pipelines are up to date.`
  ```bash
  git clone -b m4-dvc "$(git remote get-url origin)" /tmp/airfoil-clean && cd /tmp/airfoil-clean
  uv sync && dvc pull && dvc status
  ```
- [ ] **The dataset checks pass on the pulled file.**
  ```bash
  uv run scripts/build_dataset.py --check
  ```
  → `data v2: 295,326 rows  1609 airfoils (1625 manifest - 16 dead)  20 features  3 targets`
- [ ] **The dataset rebuilds from the pulled inputs.** → `identical`
  ```bash
  uv run scripts/build_dataset.py --out /tmp/ds_v2.parquet
  uv run python -c "import pandas as pd; pd.testing.assert_frame_equal(pd.read_parquet('data/processed/m3_dataset_v2.parquet'), pd.read_parquet('/tmp/ds_v2.parquet')); print('identical')"
  ```
- [ ] **Two models retrain to their committed predictions.** The linear baseline takes under a minute. The shipped model's fold 0 should take a few minutes on the 5090; that figure is my guess.
  ```bash
  uv run scripts/run_cv.py --model linear --out /tmp/linear.parquet
  uv run scripts/run_cv.py --model mlp_tuned --folds 0 --out /tmp/tuned0.parquet
  uv run python - <<'EOF'
  import numpy as np, pandas as pd
  KEY = ["airfoil", "re", "alpha"]
  for new, old, fold in [("/tmp/linear.parquet", "results/m3_oof_linear_v2.parquet", None),
                         ("/tmp/tuned0.parquet", "results/m3_oof_mlp_tuned_v2.parquet", 0)]:
      a, b = pd.read_parquet(new), pd.read_parquet(old)
      if fold is not None:
          b = b[b.fold == fold]
      m = a.merge(b, on=KEY, suffixes=("_new", "_old"), validate="one_to_one")
      assert len(m) == len(a) == len(b), "row sets differ"
      print(old, {t: float(np.abs(m[f"{t}_pred_new"] - m[f"{t}_pred_old"]).max())
                  for t in ("cl", "log10_cd", "cm")})
  EOF
  ```
  → Zeros for `mlp_tuned`. Zeros, or at most ~1e-12, for linear. This is M4's "a clean clone reproduces M3" at one-fifth scale, three weeks early.
- [ ] **If a number isn't zero**, bring it to me before changing anything. Around 1e-6 means run-to-run noise that wasn't there before. Around 1e-2 means a different training run: something changed between the commit that trained the model and today.
- [ ] **Merge.** → `main` pushed, branch deleted.
  ```bash
  cd ~/airfoil-surrogate && git switch main && git merge --no-ff m4-dvc && git push
  git branch -d m4-dvc && git push origin --delete m4-dvc
  ```

**Block 2: say it in the README (30 min).** No new document: your "Reproducing" section already lists every command.

- [ ] **Three edits.** → Committed and pushed.
  1. *Data* paragraph: `data/` is no longer "gitignored and regenerable" but versioned with DVC; `dvc pull` after cloning.
  2. *Reproducing*: a "From a clean clone" block at the top with `uv sync`, `dvc pull`, and the gate commands above with their expected output.
  3. The M4 row: in progress, data under DVC.

---

## If a day drops

- Wednesday's chapter moves first; it can be read any time before week 3. A quiz that runs long moves next.
- Thursday's rehearsal folds into the start of Saturday.
- The weekend gate does not move. Without it DVC is installed but unproven.

## If you're ahead

- Course week 2, first videos (*Modeling overview · Key challenges · Why low average error isn't good enough*).
- `uv add --dev pytest`, and `uv run ruff check --statistics` to see where the count stands since September's `ruff --fix`.
- "Hidden Technical Debt in Machine Learning Systems" (Sculley and colleagues, Google, 2015, 9 pages), if the sick weekend didn't get to it. [PDF](https://proceedings.neurips.cc/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf)

## Work list for weeks 2 and 3, from reading your scripts

Check it and add what I missed. Next Monday's plan is built from it.

- **Parameters live in code.** `GBM_PARAMS`, `EARLY_STOPPING_ROUNDS`, `VAL_FRACTION`, `SEED` in `train_gbm.py`; `MLP_PARAMS`, `MLP_TUNED`, `STOP_METRIC` in `train_mlp.py`; `DATA_VERSION` in `versions.py`; the model list in `run_cv.py`. "Config-driven" means one file per run holds these. *Week 2.*
- **A predictions file doesn't know where it came from.** It carries no commit, no parameters and no data hash, and each report stamps the commit the analysis ran at. An MLflow run per `run_cv.py` call records all of it. *Week 2.*
- **No trained model is saved.** `fit_predict_mlp` returns predictions and discards the network and its `Standardizer`. M5 can't serve what was never saved. *Week 2.*
- **Shared functions are imported script to script** (`split_train_val`, `compute_floor`, `git_hash`, `lift_curve_slopes`). Your own note in `cv_harness.py` says M4 is when they move into the package. *Week 3, with the tests.*
- **The tests mostly exist already, as gates:** `build_dataset.py --check`, `make_folds.py --check`, `fit_cst.py --gates`, `train_mlp.py --gates`. pytest wraps them. *Week 3.*

## Parked — not this week

- **The α-frame fix.** Your README says "to be fixed in M4". I'd move it to straight after M4: it changes the data and every number, and M4's gate is reproducing M3's numbers. Your call; if you agree, change that sentence in Block 2.
- **Moving `results/*.parquet` to DVC.** Your September note in `NOTES.md` calls DVC their right home. With only a local remote, moving them would make a clone on any other machine unable to rebuild the reports. Decide together with the public remote.
- **A public DVC remote.** The local one proves the mechanism but isn't a backup and can't serve a reader of the public repo. Decide at M6.
- **DVC pipelines** (`dvc.yaml`, `dvc repro`). Possibly week 3's "one command"; a plain script may do.
- **From the M3 write-up:** the cause of LightGBM's run-to-run variation; validation membership by per-airfoil hash; `analyze_cv`'s worst-Re column. Weeks 2–3 if time.
- **Everything about the model:** confidence signal, seed ensemble, residual learning. After M4.

## What to bring me

- Tuesday's four outputs.
- The gate's comparison line, zeros or not.
- Next Monday: what the week took in hours, and how long the quizzes really are.

## Things I can't see from here

1. Whether Friday 9 Oct is a work day.
2. Your `.gitignore`, and what is in `data/processed` beyond the files `versions.py` names. Tuesday answers it.
3. How long `mlp_tuned` takes on one fold.
4. The length of the graded quizzes, the size of the course's final project, and the length of course week 3's and the Zoomcamp's videos.
