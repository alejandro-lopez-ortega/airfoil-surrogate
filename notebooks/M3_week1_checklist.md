# M3 — Week 1 of 3: the first honest number
**Window:** Mon 14 Sep → Sun 20 Sep 2026
**Milestone due:** Sun 4 Oct — hard, and the project's load-bearing checkpoint
**This week's goal:** An end-to-end pipeline — geometry → features → frozen airfoil-grouped split → LightGBM → held-out error on cl/cd/cm per Re — with a dumb-baseline floor underneath it and a NeuralFoil reference beside it, written into the repo. **No MLP this week.**
**Format:** ACTION → EXPECTED RESULT. Do not proceed past a failed gate.

---

## Where you are

- **M2 signed off Sep 12–13, tag `m2`**, a day early. 1,628 airfoils × 5 Re × 41 α = 333,740 rows, 88.6% converged → **~295k usable rows.** Three files joined on `(airfoil, re)`: rows, meta, qc.
- **M3 definition of done:** LightGBM baseline *and* MLP, both trained; held-out error on Cl/Cd/Cm with a group-wise split; benchmarked against NeuralFoil and XFOIL truth; results written up in the repo.
- **Three weeks, one theme each:** this week GBM end-to-end → week 2 MLP on the 5090 with tuning-playbook discipline → week 3 error analysis, write-up, tag `m3`.
- **Decision gate Oct 4, unchanged:** slipped more than two weeks → cut to 3 Re, drop the MLP, ship the GBM.
- **Two M2 findings that shape this week:** `cl_zigzag` is deterministic, so a flexible model *will* fit the low-Re oscillation and a same-sweep validation won't reveal it. `cl_max` is a truncation artifact in 92.7% of Re=1e7 sweeps — irrelevant to row-level regression, relevant the moment anyone reports a derived quantity.

---

## Decisions, decided up front — Monday, before any code

Write these into `NOTES.md` as *M3 decisions*. They're the record M4 will later formalize as config.

**1. Geometry = Kulfan CST, 18 numbers, via AeroSandbox.** The CST-vs-NeuralFoil question collapses: NeuralFoil's own input *is* 8-per-side CST plus the leading-edge modification and TE thickness — 18 parameters. `from aerosandbox.geometry.airfoil.airfoil_families import get_kulfan_parameters, get_kulfan_coordinates`. One representation for everything, and the NeuralFoil benchmark becomes apples-to-apples on inputs. Raw or resampled coordinates: not in v1.

**2. Split = 5 folds grouped by airfoil, seeded, frozen to disk.** `data/splits/m3_folds_v1.csv` with `(airfoil, fold)`. GBM, MLP and NeuralFoil are all scored on the same test airfoils, or the comparison means nothing. Known residual leak: near-duplicate geometries (`naca0012`, `n0012`, …) can straddle folds. Not fixed this week — *measured* in week 3 and stated in the write-up.

**3. Rows = converged only. Targets = cl, log10(cd), cm.** cd spans more than an order of magnitude; a linear-cd model spends its capacity on the drag bucket at low Re and gets the polar's floor wrong at high Re. Train on the log, report on cd in original units. No training on NaN rows, no imputation.

**4. Inputs = 18 CST + log10(Re) + α.** Twenty features. No engineered thickness or camber yet — a GBM can find them; add only if week-3 error analysis says so.

**5. Metrics = MAE and RMSE per target, per Re and overall — with a floor.** Floor = per-(Re, α) mean over the training airfoils. A GBM number without that floor tells nobody whether geometry was learned. R² goes in the table but never leads.

**6. `cl_zigzag`: don't filter, stratify.** Report held-out error binned by `cl_zigzag` and by Re. Whether to weight or drop is a week-2 decision made from that table, not from intuition.

**7. Out of scope for v1, written down so they stop nagging:** BL-state outputs (the coefficient route is what the M2 schema is — settled); a convergence classifier; hyperparameter search; leave-one-Re-out; MLflow/DVC (M4); any change to the geometry representation.

---

## Session A — Cold start + decisions
**Mon 14 Sep · ~30–45 min**

- [ ] `git status` clean; `git tag` lists `m2`; GitHub shows it — you pushed in a hurry → both true
- [ ] `pip show lightgbm aerosandbox neuralfoil` → all three present. If lightgbm is missing, `pip install lightgbm`; CPU is fine, ~295k × 20 trains in seconds
- [ ] Re-read `docs/DATA_CARD.md` §7 and §8. Your past self wrote §8 for this exact moment → at least one thing you'd already forgotten
- [ ] Write the seven decisions into `NOTES.md` → committed as `m3: decisions`
- [ ] Skeleton: `src/features/geometry.py`, `src/data/split.py`, `src/data/load.py`, `src/models/baseline.py`, `src/models/train_gbm.py`, `results/` — a docstring each, nothing else → the shape of the week exists on disk

---

## Session B — Geometry → CST-18
**Tue 15 Sep · ~1 h**

- [ ] `geometry.py`: for every airfoil in the **M2 manifest** (1,628, not 1,665 — honour the exclusions), read the `.dat`, `get_kulfan_parameters(coords, n_weights_per_side=8)` → 18 numbers. Time it serially first; a least-squares fit per airfoil is milliseconds, so Session L's process-pool note probably doesn't apply → `data/processed/geometry_cst18_v1.csv`, 1,628 rows: `airfoil, u0..u7, l0..l7, le_weight, te_thickness, fit_max_dy`
- [ ] Fit residual: `get_kulfan_coordinates(params)` back to coordinates, interpolate onto the raw x-stations, `fit_max_dy = max|Δy|/c` → bulk below ~1e-3; print the 10 worst. Sharp-nosed and reflexed-TE sections will be there — that's a data card §7 addition, not a bug
- [ ] Symmetric gate: `naca0012` → `upper_weights ≈ −lower_weights`, `le_weight ≈ 0`, `te_thickness ≈` the file's actual TE gap → holds to ~1e-3
- [ ] **NeuralFoil gate — the real test of Tuesday.** `neuralfoil.get_aero_from_kulfan_parameters(params_naca0012, alpha=5, Re=1e6, n_crit=9)` → CL within ~0.02 of your XFOIL 0.5580. Off by 0.1 or more → dict keys, Selig ordering of the `.dat`, or normalization. One line, and it validates the whole session
- [ ] Commit: `m3: cst18 geometry features`

---

## Session C — Frozen split + loader
**Wed 16 Sep · ~1 h**

- [ ] `split.py`: shuffle the 1,628 airfoil names with `numpy.random.default_rng(42)`, `fold = i % 5`, write `data/splits/m3_folds_v1.csv`. Do it by hand rather than `GroupKFold` — sklearn's group folds aren't shuffled by default and you want the seed visible → 1,628 rows, folds of 325/326, every airfoil in exactly one fold
- [ ] `load.py`: join rows + qc + geometry; filter `converged`; build X (20 cols), y (`cl`, `log10(cd)`, `cm`), and carry `airfoil`, `fold`, `cl_zigzag`, `post_stall` as **metadata columns, not features**. Cache to `data/processed/m3_dataset_v1.parquet` — this also retires the M2 "saved as Parquet" line that ended up CSV → ~295k rows; asserts: no NaN in X or y; `cd > 0` before the log; every row's fold equals its airfoil's fold
- [ ] Leak check written as a test, not a print: for every fold, `set(train.airfoil) & set(test.airfoil) == set()` → passes. This is the one assertion that never gets deleted
- [ ] Commit: `m3: frozen airfoil folds + dataset loader`

---

## Session D — Floor, then first GBM
**Thu 17 Sep · ~1 h**

- [ ] `baseline.py`, fold 0 held out: predict each test row with the training mean at its `(re, alpha)` → MAE/RMSE for cl, cd, cm in `results/m3_floor_v1.md`. These are what "the model learned geometry" is measured against
- [ ] `train_gbm.py`: one LightGBM regressor per target, near-default (`n_estimators=2000, learning_rate=0.05, num_leaves=63`), early stopping on a validation slice **carved from the training airfoils by airfoil — never from test**. Fold 0 only → trains in under a minute
- [ ] Gate: GBM beats the floor by roughly an order of magnitude on cl, and clearly on cd and cm. **GBM ≈ floor means geometry isn't joined to the right rows** — check the airfoil key: `.dat` stem vs the name column, case, T/F sanitization
- [ ] Commit: `m3: floor + gbm fold-0`

---

## Session E — Full 5-fold run + aerodynamic sanity
**Fri 18 Sep · ~2–3 h · the Friday block**

- [ ] 5-fold CV, GBM per target, same params; collect out-of-fold predictions for every row → `results/m3_gbm_v1_oof.parquet` (`airfoil, re, alpha, y_true, y_pred` × 3 targets)
- [ ] Metrics table: overall, per Re, per `cl_zigzag` quintile; cd in original units → `results/m3_gbm_v1.md` with git hash, params, fold file, row counts
- [ ] Sanity, with your judgment, on out-of-fold predictions:
  - Predicted lift-curve slope, α ∈ [−2, 6]°, Re=1e6 → median ≈ 0.11/deg, the QC number
  - A symmetric section: predicted cl(0°) ≈ 0, cm ≈ 0 → yes
  - cd polars for 3 held-out airfoils at all 5 Re → U-shaped, floor falling with Re; save to `results/figs/`
  - Worst 20 rows by |Δcl| → expect Re=1e5 and high `cl_zigzag`. If it's smooth high-Re polars instead, that's a real finding
- [ ] Feature importance by gain: α and Re dominate cl; Re high for cd. One CST weight dominating oddly → look at it, don't tune around it
- [ ] Commit

---

## Session F — NeuralFoil reference
**Sat 19 Sep · ~2 h**

- [ ] For all 1,628 × 5 Re: `get_aero_from_kulfan_parameters(params, alpha=<41-vector>, Re=re, n_crit=9, model_size="large")` — 8,140 calls, pure NumPy, fast → `results/neuralfoil_v1.parquet` with CL, CD, CM, `analysis_confidence`
- [ ] Same metric table against your XFOIL truth, **same converged-row mask, same per-Re / per-zigzag bins** → `results/m3_neuralfoil_ref_v1.md`
- [ ] Caveats written next to the number, not in a footnote: NeuralFoil is a *reference*, not a fair contest — trained on XFOIL output, very likely including UIUC sections; different XFOIL build and paneling; its own retry policy. Beating your GBM everywhere is expected. Where your GBM beats it — plausibly low Re, where your labels *are* the thing it's approximating — is the interesting cell
- [ ] `analysis_confidence` vs your `converged` flag → agreement rate. A free external cross-check of your convergence label
- [ ] Commit

---

## Session G — Write-up, then stop
**Sun 20 Sep · ~1 h**

- [ ] `NOTES.md` week entry: the three tables (floor / GBM / NeuralFoil), the surprises, and the week-2 decisions this creates — weight or drop by `cl_zigzag`; what the per-Re GBM error says about what's learnable at 1e5; MLP input standardization
- [ ] README: one line — *Baseline results: `results/m3_gbm_v1.md`*
- [ ] Commit, push. **No tag** — `m3` is Oct 4

---

## WEEK-1 GATE

- [ ] Frozen fold file exists, and a leak assertion runs
- [ ] CST-18 for all 1,628 airfoils with a fit residual, validated through NeuralFoil on `naca0012`
- [ ] Floor, GBM 5-fold, NeuralFoil reference — three tables, same metrics, same mask
- [ ] Every number traceable to a git hash and a config in the results file
- [ ] Zero MLP code written

Budget: A 0.5 + B 1 + C 1 + D 1 + E 2.5 + F 2 + G 1 ≈ **9 h**, against the ~8 h/week Phase 1 plan. F is the flex.

---

## If a weekday slips

B and C are load-bearing; D–F compress. Push F (NeuralFoil) into week 2 before touching E. If Saturday arrives without fold-0 GBM numbers, the week's real deliverable is B + C + D on one fold — still an honest number, and week 2 opens with E.

---

## What to bring me

- The 10 worst CST fit residuals, names and numbers — parameterization limit or bad `.dat`, I can usually tell
- The floor-vs-GBM table, *before* you interpret it
- Any out-of-fold polar that doesn't look like an airfoil
- A NeuralFoil-vs-XFOIL disagreement on a smooth high-Re polar, if one shows up

## Things I can't see from here — when you're at the computer

1. `head -1 data/processed/qc_m2_polars_v1.csv` — the exact QC column names, so the loader uses what exists rather than what I remember
2. Data card §8 as you actually wrote it — if it disagrees with the seven decisions above, §8 wins; tell me what changed
3. `pip show lightgbm aerosandbox` — presence and versions
