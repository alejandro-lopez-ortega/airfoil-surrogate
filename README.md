# airfoil-surrogate

![ci](https://github.com/alejandro-lopez-ortega/airfoil-surrogate/actions/workflows/ci.yml/badge.svg)

A neural-network surrogate of [XFOIL](https://web.mit.edu/drela/Public/web/xfoil/). Give it the
coordinates of a two-dimensional airfoil section and a Reynolds number, and it returns the lift,
drag and pitching-moment polar that XFOIL would compute, from −5° to 15°: in about 15 ms on two
CPU threads, against about 1.2 s for XFOIL. It is trained on a purpose-built dataset of XFOIL
polars for 1,625 sections of the
[UIUC Airfoil Coordinates Database](https://m-selig.ae.illinois.edu/ads/coord_database.html), and
every accuracy figure below is measured on sections that the network being scored never saw.

- **Try it:** [the live demo](https://airfoil-surrogate-504062016617.us-west1.run.app). It sleeps
  when idle, so the first load takes about 30 s.
- **Read how it was built and tested:** [the write-up](docs/WRITEUP.md): how the airfoils were
  selected, how the models were scored, where they fail, and how far to trust one prediction.
- **Reproduce it:** every number rebuilds from a clean clone with public data ([below](#reproduce-it)).

![the page](results/figs/m6/ui_example.png)
*NACA 0012 thickened to 15.6 %, a shape that isn't in the training set: its closest training
airfoil is NACA 0015, 0.30 % chord away.*

## How good it is

Mean absolute error over the 295,326 converged XFOIL points, each predicted by a network that
did not see its airfoil (five-fold cross-validation grouped by airfoil):

| | lift, cl | drag, cd | moment, cm |
|---|---|---|---|
| **this surrogate** | **0.034** | **0.00191** | **0.0045** |
| [NeuralFoil](https://arxiv.org/abs/2503.16323) `large`, on the same sections | 0.033 | 0.00190 | 0.0049 |

- A lift error of 0.034 is about 0.3° of angle of attack.
- The error grows with the distance from a section to the closest training airfoil: about 1.6
  times the average beyond 1 % of chord, and about 4 times beyond 2 %. The page and the API report
  that distance for every input, and the page warns at both thresholds.
- The page shades a band around each curve: the spread of the five networks, widened so that it
  contained XFOIL's value in about two out of three cases on airfoils the networks had not seen.
  Read it as a ranking: a wider band means a less reliable prediction. A miss can be much larger
  than the band.
- It is a surrogate of XFOIL, not of the real flow, and it inherits XFOIL's limits, most of all at
  low Reynolds number. It covers single-element sections from 4 % to 30 % thick, Reynolds numbers
  from 1×10⁵ to 1×10⁷ and angles from −5° to 15°, in incompressible flow with free transition
  (n_crit = 9).

NeuralFoil is a reference point, not a fair competitor: its training shapes are blends of airfoils
drawn mostly from the UIUC database, so it has seen shapes very close to these sections. The full
comparison, the failure cases and the measurement of
both indicators are in [the write-up](docs/WRITEUP.md).

## Use it

**On the page**, upload a `.dat` file (Selig order, as in the UIUC database), pick a Reynolds
number, and it draws the polar (cl, cd and cm against α, and cl against cd), the section (the
file's points, the 18-number shape fit the networks see, and the closest airfoil they were
trained on), and a table of checks: the file's rotation, the fit's error, unusual shape weights,
the closest training airfoil and its distance. The polar downloads as a CSV file. Three example
sections are built in.

**From Python**, with a clone and `dvc pull` ([below](#reproduce-it)):

```python
import numpy as np
from airfoil_surrogate.features import DEFAULT_ALPHAS
from airfoil_surrogate.geometry import load_coordinates
from airfoil_surrogate.surrogate import Surrogate, predict_polar

s = Surrogate.load("models/mlp_tuned_v2", device="cpu")
coords = load_coordinates("src/airfoil_surrogate/examples/clarky.dat")
polar, diag = predict_polar(s, coords, 1e6, np.asarray(DEFAULT_ALPHAS), name="clarky")
print(polar[["alpha", "cl", "cd", "cm", "cl_spread"]].head())
```

**Over HTTP**, `POST /polar` takes a section's coordinates (Selig order, any scale or rotation), a
Reynolds number and, optionally, the angles; it returns the polar (cl, cd and cm, each with the
spread of the five networks beside it) and the shape fit's diagnostics. Angles and Reynolds
numbers outside the training grid are refused with a 422, exactly as `predict_polar` refuses them.
The live demo serves it at `/polar`, described at `/docs`.

## Reproduce it

Everything runs through [uv](https://docs.astral.sh/uv/), with [DVC](https://dvc.org) 3.x for the
data and the networks, which come from a public, read-only remote: no account or credentials.
No XFOIL is needed.

```bash
git clone https://github.com/alejandro-lopez-ortega/airfoil-surrogate.git
cd airfoil-surrogate
uv sync
dvc pull                        # data/raw, data/processed, models: about 150 MB
uv run pytest -m "not data"     # the code: 139 tests, under a minute, no data needed
uv run pytest -m data           # the M3 numbers and the serving path: 10 gates, about 10 minutes on the GPU
uv run scripts/check_serving.py models/mlp_tuned_v2 results/m3_oof_mlp_tuned_v2.parquet   # the serving path reproduces M3 from the .dat files
uv run uvicorn airfoil_surrogate.ui:app     # the page at http://localhost:8000/; the API at /polar, /health, /docs
```

The exact tolerances of the data gates hold on an NVIDIA GPU with CUDA. On a CPU the networks run,
more slowly, and their predictions differ from the committed ones by up to ~3e-6. What each gate
checks is under [Reproducing, step by step](#reproducing-step-by-step).

---

# Details

## Project history

**Status:** M6 complete (2026-12-09), tag `m6`. Every decision and finding is recorded, dated, in
[`NOTES.md`](NOTES.md).

| milestone | what | state |
|---|---|---|
| M0 | environment: WSL2, GPU, XFOIL built from source, NeuralFoil | done |
| M1 | XFOIL driver: 20 airfoils → CSV, survives non-convergence and hangs; UIUC geometry audit | done — tag `m1` |
| M2 | the polar dataset | done — [data card v1](docs/DATA_CARD.md) |
| M3 | surrogate models, benchmarked | done — tag `m3`: [write-up](results/m3_summary.md), [results](results/m3_models_v2.md), [data card v2](docs/DATA_CARD_v2.md) |
| M4 | reproducibility: a clean clone reproduces M3's metrics | done — tag `m4`: data and models under DVC; parameters in `configs/train.toml`; runs recorded in MLflow; `pytest -m data` reproduces M3 from a clean clone; ruff and tests in CI |
| M5 | serving the surrogate | done — tag `m5`: the serving path as a package (`predict_polar`); a web page and the API (`POST /polar`, `GET /health`) in one Docker image; deployed on Google Cloud Run ([live](https://airfoil-surrogate-504062016617.us-west1.run.app)); ~86× faster than XFOIL per polar on 2 CPU threads ([latency](results/m5_latency.md)) |
| M6 | calibration and release | done — tag `m6`: the page's band and closest-airfoil distance measured against error on unseen airfoils, and the page reads them that way ([distance](results/m6_calibration_distance_v2.md), [band](results/m6_calibration_band_v2.md)); a public DVC remote; [the write-up](docs/WRITEUP.md) |
| next | labels computed on the fitted shapes (data v3) | planned: XFOIL rerun on the CST-18 shapes, with α from the chord line |

## Results (M3, data v2)

Five-fold cross-validation **grouped by airfoil**: every airfoil is scored by a
model that never saw it. All models on identical rows. Mean absolute error; cd
in original units. Full tables, per-fold differences, error correlations and
splits by Reynolds number: [`results/m3_models_v2.md`](results/m3_models_v2.md).

| model | cl | cd | cm |
|---|---|---|---|
| floor — mean polar per (Re, α), no geometry | 0.195 | 0.00606 | 0.0414 |
| linear — floor + a shift linear in the shape (thin-airfoil theory) | 0.085 | 0.00592 | 0.0132 |
| GBM (LightGBM, untuned) | 0.061 | 0.00330 | 0.0106 |
| MLP, untuned (256 × 3) | 0.040 | 0.00250 | 0.0054 |
| **MLP, tuned (1024 × 5)** — the served model's five networks | **0.034** | **0.00191** | **0.0045** |
| NeuralFoil `large` — reference, not a contest | 0.033 | 0.00190 | 0.0049 |

- **What is served:** the average of the five fold networks, with their spread
  returned beside each prediction. The numbers above are each network's error on
  airfoils it never saw. The served model averages the five, and the average does
  better. To measure it, each fold in turn was set aside, and four networks were
  trained without it, each also leaving out a different one of the other four
  folds, so that each saw three fifths of the airfoils. On the set-aside fold,
  which none of the four had seen, their average scored cl 0.0296, against 0.0360
  for one network alone: 18 % lower ([band](results/m6_calibration_band_v2.md)).
  The served five, each trained on four fifths, should do at least as well on a
  new shape. A demo on a UIUC
  section looks better still: every UIUC airfoil was in the training set of four
  of the five.
- The tuned MLP beats the GBM in every fold. Its hyperparameters were chosen
  on validation data only: a 30-run sweep, recorded in
  `results/m3_mlp_sweep_v2.csv`. The GBM was never tuned, so MLP-untuned vs
  GBM is the like-for-like comparison.
- NeuralFoil was trained on XFOIL solutions for blends of three parent airfoils
  drawn from a database of 2,174 sections, most of them from UIUC, so it has seen
  shapes very close to these sections: a reference point, not a fair competitor.
- **Known failure modes, open work:** flexible models extrapolate badly on rare
  shapes (`fx62k153`) and in rare flow regimes (`goe531` at Re 1×10⁵), and rotated
  sections carry an α-frame mismatch between the shape inputs and the labels: XFOIL
  measured α in each file's own frame, while the shape inputs use the chord line. About
  30 airfoils are rotated by more than 1°, `stcyr234` by 3.7°. The clearest case is one
  section filed twice: `sc1095r8` is `sc1094r8` drawn 1.0° nose-down, and its XFOIL cl is
  0.11 lower at every angle at Re ≥ 1×10⁶ ([twins](results/m6_twin_labels_v2.md)). The
  served model measures α from the chord line and reports the file's rotation
  (`norm_rotation_deg`, positive = nose-up); relabelling the training data (XFOIL rerun
  on the fitted shapes, α from the chord line) is planned next. The served model has no
  output clamp. Details: [the write-up](docs/WRITEUP.md), Secs. III.D, VI.C and VIII.F.

## Data

**1,625 airfoils × 5 Reynolds numbers (1×10⁵ – 1×10⁷) × 41 angles (−5° to +15°)
= 333,125 rows**, computed with XFOIL 6.99, with an explicit convergence flag on
every row. Its data card is the reference:

- [`docs/DATA_CARD_v2.md`](docs/DATA_CARD_v2.md) — **current**. v1 minus three
  airfoils whose coordinate files leave long stretches of chord with no points.
  Every statistic in it is regenerated by `scripts/card_stats.py`.
- [`docs/DATA_CARD.md`](docs/DATA_CARD.md) — v1, frozen, as produced in M2.

The raw UIUC coordinates (`data/raw/`), all processed data (`data/processed/`)
and the fitted networks (`models/`) are versioned with [DVC](https://dvc.org).
Git tracks one small pointer file per folder, `data/raw.dvc`, `data/processed.dvc`
and `models.dvc`, holding a hash of the folder's contents, and `dvc pull` fetches
the files that match it. The project's default DVC remote is a public, read-only
Backblaze B2 bucket, so `dvc pull` works for anyone, with no account or
credentials. The author's machine keeps its own local remote; writing to the
bucket needs the author's keys, which are not in the repository. The other
anchors every result depends on are in git: the manifests, the fold file and the
training configuration in `configs/`, and the results.

## Reproducing, step by step

Every training parameter — the dataset version, the seed, the validation split,
each model's settings — lives in one file, [`configs/train.toml`](configs/train.toml);
the scripts read it and hold no values of their own. Every result file name carries
the dataset version.

The data gates run the scripts below, as written there, into a temporary
folder, so the pulled data and the committed predictions are never touched. They
check that the pulled dataset passes `build_dataset.py --check` (295,326 rows)
and is exactly what `build_dataset.py` rebuilds from the pulled inputs; that the
fold file matches the polars; that the CST fit of NACA 0012 means what NeuralFoil
expects (its CL at α = 5°, Re = 1×10⁶ within 0.02 of XFOIL's 0.5580); that `linear`
and `mlp_tuned` retrain to their committed predictions exactly (the MLP to the
bit, all five folds, on the GPU); that the GBM keeps its 15 tree counts and its
MAE to 1e-5; that the five pulled networks reload to the shipped model's
predictions without retraining; that the dataset's α and Re grid is the range the
serving path accepts; and that the serving path, starting from each airfoil's
`.dat` file, rebuilds the same float32 inputs bit for bit and reproduces every
committed prediction within 1e-5. From a fresh clone that pulled the public data
with no credentials, 2026-11-24: 10 passed in 522 s. On the development machine,
2026-12-06: 10 passed in 591 s.

The data-free tests (`tests/`, unmarked) cover the QC kernels, the fold file,
the cross-validation protocol, the torch path (including the least-squares gate
on synthetic data), the configuration, the saved-model round trip, the
comparison script, the serving package, the API and the page. GitHub Actions runs
them and ruff on every push, with the CPU build of PyTorch.

**M2 — the polar dataset**

```bash
uv run scripts/audit_uiuc.py                    # geometry measurements, every UIUC file
uv run scripts/build_manifest.py                # v1 manifest: configs/airfoils_m2.txt
uv run scripts/run_batch.py --airfoils configs/airfoils_m2.txt \
    --re 1e5 3e5 1e6 3e6 1e7 --workers 20 \
    --out data/processed/m2_polars_v1.csv      # XFOIL sweeps, ~15 min on 20 threads
uv run scripts/qc_polars.py --rows data/processed/m2_polars_v1.csv \
    --out data/processed/qc_m2_polars_v1.csv    # per-sweep quality measurements
```

v2 needs no new XFOIL run; it's a stricter manifest over the same polars:

```bash
uv run scripts/build_manifest.py --manifest configs/airfoils_m2_v2.txt \
    --parent configs/airfoils_m2.txt --tag m2_v2
```

**M3 — features, models, comparison**

```bash
uv run scripts/fit_cst.py                       # CST-18 shape parameters (the geometry features)
uv run scripts/cst_shape_check.py               # every fit reconstructed and checked on a dense grid
uv run scripts/build_dataset.py                 # data/processed/m3_dataset_<version>.parquet
uv run scripts/run_cv.py --model gbm            # any [models.<name>] table of configs/train.toml
uv run scripts/run_cv.py --model mlp_tuned --save-models    # also writes models/mlp_tuned_v2/fold<k>.pt
uv run scripts/eval_neuralfoil.py               # the NeuralFoil reference
uv run scripts/compare_models.py                # results/m3_models_<version>.md
```

Every `run_cv.py` call is recorded in [MLflow](https://mlflow.org): its
parameters, commit, whether the working tree was clean, the dataset's hash, the
headline errors and each fold's training curve. The store is local and
gitignored (`mlflow.db`, `mlruns/`); rerunning rebuilds it.

```bash
uv run scripts/show_runs.py                     # every recorded run, as a table
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

**M6 — calibration**

```bash
uv run scripts/calibrate_confidence.py distance   # error against distance to the closest training airfoil: results/m6_calibration_distance_v2.md (seconds)
uv run scripts/calibrate_confidence.py nested     # 20 networks, four per fold, none trained on it: results/m6_nested_oof_v2.parquet (~15 min on the GPU, resumable)
uv run scripts/calibrate_confidence.py band       # the average and the spread against the error: results/m6_calibration_band_v2.md
uv run scripts/twin_labels.py                     # same-section pairs, XFOIL label against label: results/m6_twin_labels_v2.md
```

**Gates and records**

```bash
uv run scripts/fit_cst.py --gates               # NACA 0012: shape parameters mean what NeuralFoil expects
uv run scripts/train_mlp.py --gates             # the torch path reproduces closed-form least squares
uv run scripts/sweep_mlp.py --show              # the hyperparameter sweep, ranked
uv run scripts/card_stats.py                    # the data card's numbers, recomputed
```

The fold assignment is committed (`configs/m3_folds_v1.csv`), not regenerated:
`uv run scripts/make_folds.py --check` verifies it.

## Serving

```bash
uv run uvicorn airfoil_surrogate.ui:app         # the page at http://localhost:8000/; the API at /polar, /health, /docs
uv run uvicorn airfoil_surrogate.api:app        # the API alone
uv run scripts/check_api.py                      # a running server against the package: 25 airfoils, worst |Δ|, ms per call
uv run scripts/bench_latency.py                  # one polar, the surrogate against XFOIL: results/m5_latency.md
docker build -t airfoil-surrogate \
    --build-arg GIT_COMMIT=$(git rev-parse --short HEAD) \
    --build-arg MODELS_MD5=$(grep -m1 md5 models.dvc | awk '{print $NF}') .
docker run --rm -p 8000:8000 airfoil-surrogate   # the page and the API, from the image
docker build --target test .                     # the data-free tests, inside the build
scripts/deploy_cloudrun.sh                       # build from a clean commit, push, deploy to Cloud Run (needs gcloud and the project)
```

**The page and the API** call `predict_polar` in the same process, so both give
the same numbers. The page's band is the spread of the five networks times the
factor that contained XFOIL's value in 68 % of cases on airfoils the networks had
not seen: 1.36 for cl, 1.63 for log₁₀ cd and 1.51 for cm. Its table flags a
closest training airfoil more than 1 % of chord away (⚠) and more than 2 % (⚠⚠).
The API returns the raw spread.

**The image** is `python:3.14-slim` with the package, the CPU build of PyTorch and the
five networks, built from the same `uv.lock` as everything else: 2.0 GB unpacked, 648 MB
compressed. Its labels record the commit and the models' DVC hash (`docker inspect`).
On 2026-11-10, `check_api.py` against the container reproduced the package's polars
exactly (worst 0.000e+00 over 25 airfoils). The container answers its first request
about 3 s after `docker run` (5 s when the image isn't cached in memory).

**The deployment** runs the image on Google Cloud Run, in us-west1: 2 vCPU, 1 GiB, at most one instance, asleep when nobody is using it. `scripts/deploy_cloudrun.sh` refuses uncommitted changes, builds the image, tags it with the commit, pushes it to Artifact Registry and deploys it. On 2026-11-17, `check_api.py --url` against the live service reproduced the package's polars within 1.5e-08 (4.8e-07 on the first revision, which ran on a different host). One polar takes about 100 ms of server time there, 5–7× the development machine. A visit after a quiet spell waits about 30 s while the instance starts (four wake-ups measured, 29–31 s). Google's free monthly allowance covers about 25 busy hours of the instance.

**Speed** ([`results/m5_latency.md`](results/m5_latency.md)): one polar of 41 angles,
on 125 polars (25 airfoils × 5 Reynolds numbers). XFOIL, run as the dataset was built,
takes 1.2 s (median) and returns 85 % of the angles; the surrogate takes 10 ms on 16 CPU
threads, 14 ms on 2 and 20 ms on 1, and returns all of them. That is the wait for one
polar, not throughput: XFOIL parallelises across airfoils (the M2 dataset ran at 9.4
sweeps a second on 20 threads), and the networks batch. Those figures compare both programs on the development machine; on Cloud Run's two vCPUs a polar takes about 100 ms of server time, and XFOIL was not timed there.

## Layout

```
configs/     manifests (v1, v2), the fold file, train.toml -- tracked anchors
data/        raw and processed data -- versioned with DVC; dvc pull fetches them
models/      fitted networks, one file per fold -- versioned with DVC
docs/        the write-up and the data cards
results/     reports, out-of-fold predictions (one file per model per version), figures
mlflow.db    MLflow's local index of runs, with mlruns/ -- gitignored, rebuilt by rerunning
scripts/     the pipeline, one script per step
tests/       pytest: data-free tests, and the data gates (-m data)
.github/     workflows/ci.yml: ruff and the data-free tests on every push
NOTES.md     the lab notebook
notebooks/   the manual XFOIL keystroke record
src/         airfoil_surrogate: features (the column contract), bundle (the saved model), geometry (coordinates → CST-18), surrogate (the served model, predict_polar), api (the HTTP layer), ui (the page), corpus (the training shapes, for the closest airfoil); uiuc_io and xfoil from M1–M2
Dockerfile   the serving image; .dockerignore keeps data/, .git and the caches out of its build
```

## Environment

- Python 3.14, managed by uv (`uv sync`)
- DVC 3.x for the data and the models (`uv tool install 'dvc[s3]'`); MLflow 3.x for the run records
- pytest, ruff and httpx2 (dev dependencies); ruff's rules are named in `pyproject.toml`
- XFOIL 6.99 on the path, for M2 only
- LightGBM for the GBM; PyTorch with CUDA for the MLP (CPU works, slowly);
  AeroSandbox and NeuralFoil for the shape parameters and the reference
- PyTorch is pinned in two dependency groups: `cu130` (the default, for the
  development machine) and `cpu` (for CI: `uv sync --no-group cu130 --group cpu`)
- `[project]` lists what the serving package imports (NumPy, pandas, AeroSandbox,
  FastAPI, uvicorn, Gradio, matplotlib); the pipeline's own dependencies (LightGBM, MLflow, pyarrow, …)
  are the `train` group. `uv sync` installs both; the image installs `[project]`
  and the `cpu` torch only
- Docker Engine 29 for the image (Ubuntu's `docker.io` and `docker-buildx`)
- Developed on an RTX 5090 under WSL2
- gcloud CLI for the deployment, signed in to a Google Cloud project with an Artifact Registry repository `airfoil` in us-west1 (`deploy_cloudrun.sh` reads the project from `gcloud config`)

## Known limitations

- **A surrogate of XFOIL, not of reality.** Every label is XFOIL's answer, with
  XFOIL's limitations — most importantly at low Reynolds number (data card §7).
- **Reproducibility:** the MLP pipeline is bit-reproducible on the development
  machine, and its saved networks reload to the same predictions on the GPU;
  run on a CPU they differ by up to ~3e-6. LightGBM is not bit-for-bit from run
  to run; its tree counts are stable and its MAE to ~1e-5.
- **CI checks the code, not the numbers.** The runner has no GPU, so the data gates (`pytest -m data`) run on
  the development machine, by hand before every merge. They also pass from a fresh clone that pulls the public
  data with no credentials: 10 passed in 522 s (24 Nov 2026).
- **The live demo is a demo, not a service.** It is unauthenticated; `/polar` accepts 60 calls a minute per address; one instance sleeps when idle and takes about 30 s to wake; reloading the page forgets the uploaded file. It runs on Google's Free Trial, which ends in February 2027.
- **The page's band and closest-airfoil line, measured** (M6:
  [distance](results/m6_calibration_distance_v2.md), [band](results/m6_calibration_band_v2.md)). Both track
  error; neither is an interval. The farther a shape is from its closest training airfoil, the larger the
  error: cl MAE about 0.025 within 0.005 chord, 0.052 at 0.01–0.02, 0.14 beyond 0.02. The networks' spread
  ranks errors well (rank correlation 0.80 per airfoil) but is narrow: the page widens it by 1.36 (cl),
  1.63 (log₁₀ cd) and 1.51 (cm) so that it held about two thirds of errors, fewer where it is narrowest,
  and a 95 % band would need 4.4 × for cl. The closest-airfoil distance ignores
  trailing-edge thickness, so a blunt and a sharp version of one section read as the same, though their
  XFOIL polars can differ by up to 0.1 in cl.
- **Hyperparameter selection** used fold 0's validation split, whose training
  side overlaps other folds' test airfoils, so it is not nested. The effect is
  far below the noise, but it is stated.

## License

- **Code and the trained networks in `models/`:** MIT ([LICENSE](LICENSE)).
- **The data this project generated** (XFOIL polars, CST fits, results): CC BY 4.0. It covers what this
  project computed and grants no rights in the airfoil coordinates. See [data card §1](docs/DATA_CARD_v2.md#1-dataset-summary).
- **The airfoil coordinate files are covered by neither.** The files in `data/raw/uiuc/` and
  `src/airfoil_surrogate/examples/` come from the [UIUC Airfoil Coordinates Database](https://m-selig.ae.illinois.edu/ads/coord_database.html)
  (UIUC Applied Aerodynamics Group). They are not under any license and are included with Prof. Michael Selig's
  permission so the pipeline can be reproduced. For any other use, get them from the database. See [NOTICE](NOTICE).

## Acknowledgments

Prof. Michael Selig of the UIUC Applied Aerodynamics Group gave permission to redistribute the
coordinate files with this repository. XFOIL, by Mark Drela and Harold Youngren, computed every
label. The open-source AeroSandbox and NeuralFoil libraries provided the CST fitting and the
reference model. This is a personal project, built with an AI assistant (Anthropic's Claude) as a
pair programmer and planner; [`NOTES.md`](NOTES.md) records who did what, session by session.
