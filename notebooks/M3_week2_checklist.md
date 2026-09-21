# M3 — Week 2 of 3: the MLP, under the same protocol
**Window:** Mon 21 Sep → Sun 27 Sep 2026
**Milestone due:** Sun 4 Oct — hard
**This week's goal:** A PyTorch MLP scored by *literally the same code* as the GBM — same folds, same validation carve-out, same floor, same OOF schema — tuned on validation only, with its seed noise measured before anything is interpreted, landing in one table beside floor, GBM and NeuralFoil.
**Format:** ACTION → EXPECTED RESULT. Do not proceed past a failed gate.

---

## Where you are

- **Week 1 closed 14–17 Sep**, three days early. The weekend went to family; the write-up (`results/m3_week1_summary.md`) replaced Session G. Nothing carries over.

  | | cl MAE | cd MAE | cm MAE |
  |---|---|---|---|
  | Floor | 0.1953 | 0.00606 | 0.04147 |
  | **GBM** | **0.0615** | **0.00330** | **0.01082** |
  | NeuralFoil (reference) | 0.0337 | 0.00244 | 0.00516 |

- **M3 definition of done:** GBM ✔ · MLP ☐ · group-wise held-out error ✔ · NeuralFoil + XFOIL benchmark ✔ · written up in the repo (week 3).
- **The MLP is item 2 on the project's cut list.** If Sunday 27 Sep arrives without a five-fold MLP number, week 3 gives it two more sessions and then M3 ships GBM-only with honest framing. Oct 4 does not move.

---

## What is different this week

Three things LightGBM gave you for free, which a network does not:

| | GBM | MLP |
|---|---|---|
| Feature scale | invariant | CST is O(0.1), α is O(10), log₁₀Re is O(6) — you standardise, and *where the statistics come from* is a leak question |
| Determinism | fold 0 reproduced to the last digit | seed changes the answer; that noise has to be measured before any comparison means anything |
| Best iteration | `best_iteration_`, handled | you snapshot and restore the best weights yourself, and the obvious way of doing it is silently wrong |

And one thing that did not exist last week at all: **the GBM was never tuned, so there was no way to leak through hyperparameter selection. Now there is.**

---

## Decisions, decided up front — Monday, before any code

Into `NOTES.md` as *M3 week-2 decisions*.

**1. One harness, model passed in.** `scripts/cv_harness.py` owns the split, the floor, the OOF schema and the assertions; a model is a function `fit_predict(train, val, test)`. "The same protocol" should mean the same lines of code, not a careful copy — copies drift. Proof it changed nothing: the GBM through the harness reproduces `m3_oof_v1.parquet` exactly.

**2. Standardise inputs *and* targets; statistics from `train` only, per fold.** Not train+val, not the whole dataset. This is the third appearance of the same trap — outer split, validation carve-out, now the scaler. Week 1's §7 only said inputs. Targets matter as soon as one network predicts all three: by variance cl is roughly 0.36, log₁₀cd 0.09, cm 0.003 (my estimates from Session F's spreads — `df[TARGETS].var()` settles it), so an unscaled summed MSE is about 100:1 cl:cm and the "multi-output" network is a cl network with two decorative outputs. Predictions are inverse-transformed before they leave the model. The harness never sees a z-score, and no MAE in z-units is ever written down as a result.

**3. The v0 network is boring on purpose.** `[256, 256, 256]`, SiLU, ~138k parameters. AdamW, lr 1e-3, weight decay 1e-4, batch 1024, constant LR. MSE. Max 500 epochs, early stopping patience 30 on validation loss, best weights restored. No dropout, no normalisation layers, no schedule. Everything interesting is a Friday experiment measured against this.

**4. Joint three-output network first.** It is the natural design, a third of the cost, and one artefact to serve at M5. "Three independent networks" — the GBM's actual structure — is a Friday experiment against it, per week-1 §7.4.

**5. Loss = MSE on standardised targets, equal weights.** Same objective family as the GBM's L2, so a difference between models is not a difference between losses. Huber is a week-3 question, relevant only if `s9104`-type labels turn out to steer the fit.

**6. Whole dataset on the GPU. No `DataLoader`.** 295,653 × 23 float32 is 27 MB. A DataLoader would spend its time collating 1,024 rows in Python while the 5090 idles. `torch.randperm(n, device="cuda")` per epoch, then slice.

**7. Tune on validation only — enforced, not promised.** The sweep script drops fold 0 on its first line and never computes a test metric; it cannot leak what it never loads. Fold 0's test airfoils get looked at once, by the chosen config, through the harness. Budget: **30 runs**, recorded. Known impurity, stated in the write-up: hyperparameters are chosen non-nested (fold 0's train+val contains airfoils that are test in folds 1–4). At 30 configs over 3 knobs the bias is far below the noise bar; nested CV would cost 5× for nothing visible.

**8. The noise bar: measure seed SD before interpreting anything.** Bar on cl = **max(0.003, 2 × seed SD)**, written down Thursday before Friday's numbers exist. A refinement to the line I wrote in week-1 §3.1: the 0.0027 behind "±0.003" is the fold-to-fold SD of the *level* — how much one fold's MAE moves with which airfoils are in it. GBM and MLP are scored on the same airfoils in each fold, so most of that cancels in the *difference*, and 0.003 is conservative for a paired comparison. Keep it — conservative is the right direction to be wrong — but always report the five per-fold paired differences beside it: five of five with the same sign is information even when each is small. What does *not* cancel is seed noise, which the GBM never had.

**9. Predictions before numbers.** Yours and mine, in `NOTES.md`, before Wednesday's first run. Mine are at the bottom of this file. My week-1 record is 0 for 2.

**10. Out of scope, written down so they stop nagging:** residual blocks, Fourier features, attention, physics-informed losses; seed ensembling (week 3, optional — it is a different model, not a tuned one); engineered thickness/camber features; de-duplication; the convergence classifier; MLflow/W&B (M4 — a CSV per sweep is the tracker this week); `torch.compile` (Python 3.14, not worth an evening).

---

## Session A — Cold start; make week 1's tooling model-agnostic; prove nothing moved
**Mon 21 Sep · ~45 min · files delivered with this checklist**

- [ ] `git status` clean; `results/m3_week1_summary.md` committed with your edits → both true
- [ ] `uv run scripts/check_gpu.py` → 5090, capability `(12, 0)`, three-digit TFLOP/s. It has been a month and Windows updates drivers by itself
- [ ] `uvx ruff check scripts/ --select F401,F811` → 10 findings (I ran it on your uploads). Four matter: `from math import perm` in `train_gbm.py`; `from curses import raw`, `from sys import audit`, `from tkinter.font import names` in `fit_cst.py`. IDE auto-imports, each then shadowed by a local variable of the same name, so they do nothing — until the module is not there. `tkinter` is missing from slim Docker images (M5), `curses` from Windows Python. Add `--fix` and they go → ruff clean, and `uv run scripts/fit_cst.py --gates` still prints CL = 0.5580
- [ ] Copy in `cv_harness.py` and the new `run_cv.py`. **Read `git diff scripts/run_cv.py`** — the loop body moved into `fit_predict_gbm`, nothing else should surprise you
- [ ] **GATE 1 — the refactor reproduces week 1 exactly.**
  ```bash
  uv run scripts/run_cv.py --model gbm --out /tmp/oof_refactor.parquet
  uv run python -c "import pandas as pd; pd.testing.assert_frame_equal(pd.read_parquet('results/m3_oof_v1.parquet'), pd.read_parquet('/tmp/oof_refactor.parquet')); print('identical')"
  ```
  → `identical`, ~105 s. **STOP if not.** LightGBM is deterministic and the procedure is unchanged, so any difference means something moved. (Passed on a synthetic dataset with your schema, old script vs new. The one visible change: the gain/diag CSV now has `fold` as its first column. Contents identical.)
- [ ] Copy in the patched `analyze_cv.py`. It had the OOF path, `m3_gbm_v1.md` and the figure names hard-coded — pointed at an MLP file it would have overwritten the GBM report your summary cites by commit. Now `--oof` and `--tag`.
  **GATE 2 — defaults reproduce the GBM report.**
  ```bash
  cp results/m3_gbm_v1.md /tmp/gbm_before.md
  uv run scripts/analyze_cv.py
  diff /tmp/gbm_before.md results/m3_gbm_v1.md      # expect ONE line: the commit hash
  cp /tmp/gbm_before.md results/m3_gbm_v1.md        # keep the 7a24491 the summary cites
  ```
- [ ] `uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` → 2.13-ish, `True`. No new dependencies this week
- [ ] The ten decisions into `NOTES.md` → two commits: `m3w2: decisions`, `m3w2: model-agnostic harness`

---

## Session B — The torch pipeline, around the simplest possible model
**Tue 22 Sep · ~1 h · `scripts/train_mlp.py`, fold 0 only, as `train_gbm.py` was**

The point of today is that *nothing about the network is interesting*. Build every piece of plumbing around a model whose right answer is known in closed form.

- [ ] **YOURS — `Standardizer`.** `fit(train)` stores per-column mean and std for the 20 features and 3 targets; `transform`, `inverse_transform_targets`. Assert every std > 0 — one constant column is a division by zero and NaN in every weight by step 2
  → `transform(train)` has mean 0 and std 1 to ~1e-6; `inverse(transform(y)) == y` to ~1e-6; **and val's standardised means are *not* zero.** Close, not zero. If they are exactly zero, you fitted on the wrong frame
- [ ] Tensors built once, `dtype=torch.float32, device="cuda"`. Minibatches by `randperm` + slicing
- [ ] `build_mlp(hidden: list[int])` — and `hidden=[]` must give a bare `nn.Linear(20, 3)`
- [ ] Plain training loop, no early stopping yet: 300 epochs, AdamW lr 1e-2, **weight decay 0**
- [ ] **GATE — the linear gate.** With `hidden=[]` the network *is* linear regression. `np.linalg.lstsq` on the same standardised training arrays gives the exact answer. Both predict fold 0's test rows, both get inverse-transformed, both scored by `metrics()` from `train_gbm.py`
  → torch within ~2% of lstsq on all three targets
  → **off by 10% or more is a pipeline bug, not an optimisation problem.** Usual suspects, in order: predictions not inverse-transformed; scaler fitted on the wrong frame; test rows predicted in shuffled order; MAE taken against standardised truth
  → the last 1% may be slow: adjacent CST weights are strongly correlated across airfoils, so the loss surface has flat directions Adam crawls along. Do not chase it
  This is Tuesday-of-week-1's NeuralFoil gate again — CL = 0.5580 through a new code path. A known answer, reproduced, before anything unknown is attempted
- [ ] Time one epoch → well under a second. 10 s or more means the data is on the CPU
- [ ] Commit

---

## Session C — First real MLP, fold 0
**Wed 23 Sep · ~1 h**

- [ ] **Predictions into `NOTES.md` first.** cl MAE on fold 0 vs the GBM's 0.06128; which Re the MLP does best and worst at relative to the GBM
- [ ] **YOURS — early stopping with best-weights restore.** The trap: `model.state_dict()` returns *references* to the live tensors. `best = model.state_dict()` keeps training along with the model, and "restoring" it restores the last epoch. No error, no warning, slightly worse numbers forever. `copy.deepcopy(...)`, or clone each tensor
  → after restoring, recompute validation loss: it equals the best logged value to ~1e-6. **Assert that.** It is the only thing that catches this bug
- [ ] Overfit check: 10 airfoils, v0 network, weight decay 0, 300 epochs → training loss falls two-plus orders of magnitude. `cl_zigzag` is deterministic, so even the oscillating polars are memorisable. If it cannot memorise 1,800 rows, the model or optimiser is broken and no amount of data helps
- [ ] v0 config, fold 0, seed 42. Per epoch to CSV: train loss, val loss, **and val MSE per target** (z-units)
- [ ] **Look at the curves before the MAE.**
  → Expect train loss still falling long after val loss has flattened — a wide gap. Not a bug: the network sees ~189k rows but only ~1,030 *geometries*, 183 times each. The GBM did the same; you just never plotted it
  → Do the three per-target validation curves bottom out at the same epoch? If cl turns at epoch 40 and cd at 200, a joint network with one stopping point is compromising between them — first evidence on decision 4
- [ ] Fold-0 table — floor / GBM / MLP, same `metrics()` → cl ratio to floor of order 3. Near 1 means geometry is not reaching the network
- [ ] `lift_curve_slopes` on the fold-0 predictions → at Re=1e5, ~0.121 or the textbook 0.110? Same discriminating test as §4.1; the MLP has to pass it too
- [ ] Commit. **Bring me the curves before you interpret them**

---

## Session D — Seed noise; into the harness; end-to-end v0
**Thu 24 Sep · ~1 h**

Same trick as week 1: get end-to-end with the dumb config first, improve second. After tonight Friday cannot end with nothing.

- [ ] 5 seeds, fold 0, v0 config. "Seed" = initialisation + batch order. The validation split stays at 42 — it is protocol, not model
  → mean and SD of cl MAE, validation and test. **Write the bar in `NOTES.md`: max(0.003, 2 × SD).** This is the last moment it can be set honestly
- [ ] `fit_predict_mlp(train, val, test)` → predictions in original units, training curves as the diag frame. Register it in `MODELS` in `run_cv.py`
- [ ] `uv run scripts/run_cv.py --model mlp --folds 0 --out /tmp/f0.parquet` → Session C's number **within seed SD, not exactly.** GPU kernels are not bit-deterministic; "fold 0 reproduces to the last digit" was a LightGBM luxury
- [ ] `uv run scripts/run_cv.py --model mlp --out results/m3_oof_mlp_v0.parquet` → 295,653 rows, every assertion passes
- [ ] `uv run scripts/analyze_cv.py --oof results/m3_oof_mlp_v0.parquet --tag mlp_v0` → a full report, and `m3_gbm_v1.md` untouched
- [ ] Commit

---

## Session E — Tune, decide, run, compare
**Fri 25 Sep · ~4 h — the big block**

**E1 · `scripts/sweep_mlp.py`** (~30 min)
- [ ] First line after loading: `df = df[df["fold"] != 0]`. Then `split_train_val`. Loop over configs → `results/m3_mlp_sweep_v1.csv`: config, seed, best_epoch, val loss, val MAE per target *in original units*, seconds. **There is no test metric in this file because there is no test data in this script**

**E2 · The sweep** (~75 min, mostly the GPU's) — one question per round, playbook-style. lr is a *nuisance* parameter: re-swept at every setting, or the comparison between widths is really a comparison between how well 1e-3 happens to suit each
- [ ] **Round 1 — does capacity matter?** width {64, 256, 1024} × lr {3e-4, 1e-3, 3e-3}; depth 3, wd 1e-4 · 9 runs
  → my guess: nearly flat from 256 up. The bottleneck is 1,030 geometries, not parameters — same story as the GBM's tree counts wandering 1216–4002 while MAE sat still
- [ ] **Round 2 — is regularisation the lever?** best width; wd {0, 1e-4, 1e-3, 1e-2} × lr {best/3, best, 3×best} · ≤12 runs
- [ ] **Round 3 — depth and schedule.** depth {2, 5}; constant vs cosine decay · ≤6 runs
- [ ] After each round: sort by val loss; **look at the curves of the top three, not just the number**; if the winner sits on the edge of the grid, extend that axis one step (it counts against the 30)
- [ ] Stop at 30. Record the count

**E3 · Joint vs independent** (~30 min)
- [ ] Best config; one 3-output network vs three 1-output networks; 3 seeds each; fold-0 *validation* MAE per target, original units → differences inside 2 × seed SD mean keep the joint network and say so

**E4 · Freeze** — chosen config into `NOTES.md` with the run count; `MLP_PARAMS` constant in `train_mlp.py`, as `GBM_PARAMS` is. M4 turns both into config files

**E5 · The run**
- [ ] `uv run scripts/run_cv.py --model mlp` → `results/m3_oof_mlp_v1.parquet`
- [ ] `uv run scripts/analyze_cv.py --oof results/m3_oof_mlp_v1.parquet --tag mlp`

**E6 · `scripts/compare_models.py`** (~60 min) → `results/m3_models_v1.md`. Join the two OOF files and NeuralFoil on `(airfoil, re, alpha)`; assert no rows lost
- [ ] Headline: floor / GBM / MLP / NeuralFoil, identical rows, cd in original units
- [ ] **Per-fold paired differences**, MLP − GBM, all three targets → five numbers each, signs visible
- [ ] By Re, by `cl_zigzag` quintile, by `post_stall` → *where* each model wins is the finding; the overall number is the least interesting cell
- [ ] **Correlation of the two models' signed errors, per target.** The number I most want this week. Two unrelated model classes making the *same* mistakes on the same rows means the error lives in the data or the representation — the strongest support §4.2 could get. Low correlation means they fail differently, and §4.2's "signal the inputs do not determine" needs softening
- [ ] One free row: `(gbm + mlp) / 2`. A diagnostic, not a model to ship. If it beats both by more than the bar, that is the low-correlation case showing up in MAE
- [ ] `s9104` / `s9104BTE` → the MLP should fail on them as well. If it *doesn't*, look hard at why
- [ ] Lift-curve slope by Re, MLP beside GBM beside truth
- [ ] Commit

---

## Session F — Flex
**Sat 26 Sep · ~1 h · first to go if the week is short**

- [ ] **YOURS — `fit_predict_linear`**, the stub waiting in `run_cv.py`: floor + a shift linear in the 18 CST weights. It is thin-airfoil theory written as a baseline (the docstring argues why). Needs only Monday's harness and runs in seconds, so pull it forward if any weekday finishes early. **Guess the cl MAE before running.** Near 0.0615 → the GBM mostly learned thin-airfoil theory. Near 0.195 → geometry matters in ways a linear term cannot say. Either way the table becomes a ladder — floor → linear → GBM / MLP → NeuralFoil — and "removes two thirds of the floor's error" gets an honest denominator
- [ ] Predicted-polar smoothness: run your `cl_zigzag` function from `qc_polars.py` on `cl_pred` as though it were a sweep — GBM, MLP, truth, by Re. Trees predict staircases in α; anyone differentiating the surrogate, or looking at the M5 Gradio plot, will care
- [ ] `conv_frac`, `n_dead_re` → `data/processed/airfoil_meta_v1.csv`, one row per airfoil, joined at analysis time. No dataset rebuild, no CV rerun (§7.5, §5.3)

## Session G — Notes, then stop
**Sun 27 Sep · ~45 min**

- [ ] `NOTES.md` week entry: the table, the sweep in three sentences, seed SD, the per-fold differences, which predictions missed
- [ ] README: *MLP results: `results/m3_mlp_v1.md` · comparison: `results/m3_models_v1.md`*
- [ ] Commit, push. **No tag** — `m3` is Oct 4

---

## WEEK-2 GATE

- [ ] GBM through the harness reproduces `m3_oof_v1.parquet` exactly
- [ ] `hidden=[]` reproduces closed-form least squares on fold 0
- [ ] Standardisation statistics come from `train` only — asserted, not assumed
- [ ] Best-weights restore is asserted against the logged best validation loss
- [ ] Seed SD measured and the bar written down *before* Friday's comparison
- [ ] Every hyperparameter chosen on validation; the sweep script never loads fold 0's test rows; run count recorded
- [ ] `m3_oof_mlp_v1.parquet`: same rows, same schema, every row predicted once
- [ ] One table — floor / GBM / MLP / NeuralFoil — same rows, with per-fold paired differences and the error correlation
- [ ] Every number traceable to a git hash and a config

Budget: A 0.75 + B 1 + C 1 + D 1 + E 4 + F 1 + G 0.75 ≈ **9.5 h** against ~8. F is the flex.

---

## If a weekday slips

B and C are load-bearing; everything else compresses. D's seed study drops to 3 seeds. Friday's sweep drops to Round 2 alone (lr × wd, 12 runs) and E3 moves to week 3. If Friday arrives without a working fold-0 MLP, the week's deliverable is **v0, untuned, five folds** — still an honest number, arguably the fairest comparison with an untuned GBM — and week 3 opens with the sweep. If Sunday arrives without any five-fold MLP number, see the cut-list line at the top.

---

## What to bring me

- Monday: the two gate outputs. `identical`, and the one-line diff
- Tuesday: the `hidden=[]` vs lstsq table, three targets
- Wednesday: **the training curves, before the MAE** — a plot or the last 30 lines of the CSV
- Thursday: the five seed numbers
- Friday: the sweep CSV sorted by val loss, *before* you pick; then the comparison table, before you interpret it
- Any predicted polar that does not look like an airfoil's

## Things I cannot see from here — when you are at the computer

1. `git ls-files results | head` — is `results/` tracked, parquet included? It changes how carefully the gates should avoid touching it
2. `uv pip list | grep -i -E "torch|lightgbm|scikit|numpy|pandas"`
3. The signature of the `cl_zigzag` function in `qc_polars.py`, for Session F

---

## My predictions — copy into `NOTES.md` beside yours, before Wednesday

Week-1 record: 0 for 2, both overestimating a low-Re effect. Weight accordingly.

1. **cl: the MLP beats the GBM overall, by more than the bar — call it 60/40.** Guess 0.045–0.055. The argument is physical: the camber line is linear in the CST weights, thin-airfoil theory makes α_L0 a linear functional of the camber line, so cl at fixed α is to first order an *oblique linear function* of 18 inputs. A network gets that for free. Trees must build it from axis-aligned splits, in 18 dimensions, from ~1,000 geometries. The 40% is that the same 1,000 geometries let a network overfit shape harder than boosted trees do
2. **Where:** the MLP's margin is widest at high Re and low `cl_zigzag` — smooth, nearly linear — and shrinks or reverses at Re=1e5, where bubble behaviour is threshold-like in geometry and trees are at home
3. **cm: a clearer MLP win than cl.** cm_ac is linear in camber with almost no α dependence
4. **cd: a toss-up.** The GBM's mid-Re drag result (§4.3) suggests trees suit the drag bucket
5. **Error correlation between GBM and MLP on cl: above 0.7.** Both are limited by what CST-18 + α + Re does not determine, plus label noise. Below 0.4 would surprise me and would mean §4.2 is overstated
6. **Width will not matter from 256 up; weight decay will matter more than width**

---

## Parking lot — week 3, not now

- Near-duplicate leak measurement (§6.3) · `stcyr234` alignment check (§6.1) · data-card additions (§8)
- `re_worst` in `analyze_cv.py` is the Re of each airfoil's single worst *row*, not the Re with the worst *mean* error. "11 of 20 have their worst error at Re=1e5" rests on it; one post-stall point can decide it. Recompute on per-(airfoil, Re) means before that sentence reaches the final write-up
- Confidence-threshold agreement rates into `m3_neuralfoil_ref_v1.md` (§6.4)
- Huber loss · seed ensembling · engineered features — only if Friday's tables ask for them
- Convergence classifier, with the timed-out mask (§8)
- Write-up reorganised by finding; tag `m3`
