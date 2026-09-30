# M3 Week 1 — LightGBM baseline

**Period:** 14–17 Sep 2026
**Status:** week-1 objectives complete. MLP (week 2) not started.
**Artifacts:** `results/m3_gbm_v1.md` (`7a24491`), `results/m3_neuralfoil_ref_v1.md` (`4cfd396`), `results/m3_oof_v1.parquet`, `configs/m3_folds_v1.csv`

> **Corrections, 2026-09-29 (M3 week 3).** The text below stands as written in
> week 1. Where it conflicts with these notes, the notes win. The full M3
> results are in `results/m3_summary.md`.
>
> 1. **§4.2, "real signal that CST-18 + α + Re does not determine": overstated.**
>    With the same 20 inputs, the tuned MLP halves the GBM's cl error on
>    oscillating polars (0.1076 → 0.0574, identical rows of data v2), and the
>    GBM, the MLP and NeuralFoil fail on different rows (signed cl-error
>    correlations between these model classes 0.39–0.49). Most of the GBM's
>    error was the model, not the inputs. What does hold for every model: error
>    is highest at Re = 1e5 and on oscillating polars. (`results/m3_models_v2.md`)
> 2. **§4.4, "the near-duplicate pair … flagged as a residual fold leak": it
>    never leaked.** `s9104` and `s9104BTE` are in the same fold, and their
>    shapes are 0.028 chord apart: related sections, not copies.
>    (`results/m3_leak_v2.txt`)
> 3. **§6.1, "11 of 20 have their worst error at Re=1e5": withdrawn.** The count
>    used each airfoil's single worst row, so one post-stall point could decide
>    it. The per-Re table in §3.3 makes the same point without that weakness.
> 4. **§6.1, "Measured impact is second-order": true for the GBM, not for the
>    shipped model.** Five airfoils whose frames differ by more than 2° are among
>    the tuned MLP's 20 worst: `stcyr234`, `eiffel385`, `sc21006`, `rhodesg36`,
>    `n24`, at cl MAE 0.19–0.25: 58–97% of the lift offset their rotation would
>    produce at 0.11/deg, consistent with the mismatch being most of their
>    error. As the model improved, it became a larger share of what remains.
>    (`results/m3_mlp_tuned_v2.md`) The decisive check in §6.1 was run on
>    30 Sep (`scripts/frame_check.py`, `results/m3_frame_check_v2.txt`):
>    NeuralFoil's polar for `stcyr234` lines up with XFOIL's only after sliding
>    it 2.65–3.45° along α, at every Re, so the mismatch is real.
> 5. **§6.3: measured, and negligible.** 81 of 1,609 airfoils have a twin within
>    0.002 chord in another fold; leaving them out moves the tuned MLP's cl MAE
>    from 0.0337 to 0.0340. (`results/m3_leak_v2.txt`)

---

## 1. Summary

A LightGBM surrogate predicting Cl, Cd and Cm from 18 Kulfan CST weights plus α and log₁₀(Re), trained and evaluated under a 5-fold split grouped by airfoil, benchmarked against a no-geometry baseline and against NeuralFoil.

| | cl MAE | cd MAE | cm MAE |
|---|---|---|---|
| Floor (per-(Re,α) mean) | 0.1953 | 0.00606 | 0.04147 |
| **GBM** | **0.0615** | **0.00330** | **0.01082** |
| NeuralFoil (reference) | 0.0337 | 0.00244 | 0.00516 |

295,653 out-of-fold rows, 1,612 airfoils. Every row predicted exactly once by a model that never saw its airfoil.

The GBM removes about two thirds of the airfoil-to-airfoil spread that the floor leaves. NeuralFoil is better by 1.8× on cl — expected, and not a like-for-like comparison (§5.1).

---

## 2. Method

**Geometry.** Kulfan CST, 8 weights per side plus leading-edge modification and TE thickness = 18 parameters, fitted with `aerosandbox==4.2.8` `get_kulfan_parameters` (least-squares). This is NeuralFoil's own input representation, which makes the benchmark apples-to-apples on inputs.

Fit residual `fit_max_dy` (max |Δy|/c against the original coordinates): median 6.1e-4, p99 5.0e-3, max 1.2e-2. Floor is 1.2e-4 on `n0012`. **For most of the corpus the CST fit perturbs the geometry less than the paneling choice already does** — the M2 panel study found a median CL spread of 0.0017 across panel counts.

**Features (20).** 18 CST + log₁₀(Re) + α. No engineered thickness or camber. `mach` and `n_panels` are constant across the dataset and are provenance, not features.

**Targets (3).** cl, log₁₀(cd), cm. cd spans 0.00143 to 0.252 — a factor of 176 — so a linear-cd model would spend its capacity on the high-drag tail and get the high-Re polar floor wrong. Trained on the log, reported in original units.

**Split.** 5 folds grouped by airfoil, seeded, frozen to `configs/m3_folds_v1.csv` and committed. Sizes [326, 326, 326, 325, 325]. Grouping is load-bearing: a row-wise split would put α=5.0 in training and α=5.25 in test for the same section, measuring interpolation along a polar already seen rather than generalisation to new geometry. It fails silently — no warning, just an error several times better than the truth.

Early-stopping validation is carved from the training folds by airfoil (≈1030 / 258 / 324), so the stopping point is not chosen against rows the model has effectively seen.

**Rows.** Converged only, no imputation. 16 of 1,628 airfoils converged nowhere across all 5 Re and 41 α and are absent from the dataset by consequence, not by exclusion (§6.2).

**Baseline.** Per-(Re, α) mean over the *training* airfoils only. It captures everything about a polar that is not geometry — the lift-curve slope, where drag bottoms out, roughly where cm sits — and nothing else. Computing it over all airfoils would score predictions against rows that helped produce them.

---

## 3. Results

### 3.1 Headline, 5-fold out-of-fold

| target | GBM MAE | floor MAE | ratio |
|---|---|---|---|
| cl | 0.06152 | 0.19532 | 3.17 |
| log₁₀(cd) | 0.05399 | 0.09960 | 1.85 |
| cd (original units) | 0.00330 | 0.00606 | 1.84 |
| cm | 0.01082 | 0.04147 | 3.83 |

**Per-fold cl MAE: 0.0574, 0.0609, 0.0613, 0.0640, 0.0640** — ±5% around the mean. The estimate is solid, and a single fold would have told us nearly as much.

> **A GBM-vs-MLP difference under ~0.003 on cl is fold noise, not a model difference.** This threshold is fixed before the MLP is run.

In judgeable units, 0.0615 MAE on cl is equivalent to getting α wrong by 0.55° at a lift slope of 0.11/deg. It is ~36× the 0.0017 median CL spread across panel counts, so this is model error, not a data noise floor.

### 3.2 Lift-curve slope — the shape check

Fitted over α ∈ [−2, 4]°, the QC definition, on out-of-fold predictions.

| Re | true | predicted | error |
|---|---|---|---|
| 1e5 | 0.1209 | 0.1233 | +0.0023 |
| 3e5 | 0.1116 | 0.1139 | +0.0023 |
| 1e6 | 0.1100 | 0.1101 | +0.0001 |
| 3e6 | 0.1099 | 0.1093 | −0.0006 |
| 1e7 | 0.1105 | 0.1097 | −0.0008 |

MAE asks whether each point is close; this asks whether the predicted *polar* has the right shape. A model can score well pointwise and still produce a lift curve with a visibly wrong gradient, which would make it useless for design work.

### 3.3 Error structure

| cut | | | | | |
|---|---|---|---|---|---|
| **by Re** | 1e5 **0.1025** | 3e5 0.0597 | 1e6 0.0512 | 3e6 0.0486 | 1e7 **0.0468** |
| **by cl_zigzag quintile** | **0.0370** | 0.0449 | 0.0517 | 0.0677 | **0.1064** |
| **by post_stall** | False 0.0583 (n=276,513) | True 0.1075 (n=19,140) | | | |
| **by converged_via** | march 0.0613 (n=287,614) | cold_retry 0.0709 (n=8,039) | | | |

### 3.4 NeuralFoil comparison, identical rows

| Re | GBM cl | NF cl | GBM cd | NF cd |
|---|---|---|---|---|
| 1e5 | 0.1025 | 0.0453 | 0.00853 | 0.00385 |
| 3e5 | 0.0597 | 0.0315 | 0.00329 | 0.00277 |
| 1e6 | 0.0512 | 0.0337 | **0.00221** | 0.00255 |
| 3e6 | 0.0486 | 0.0320 | **0.00162** | 0.00217 |
| 1e7 | 0.0468 | 0.0262 | 0.00102 | 0.00095 |

---

## 4. Findings

### 4.1 The model learned separation-bubble physics, not thin-airfoil theory

At Re=1e5 the true median lift-curve slope is 0.121/deg against the thin-airfoil value of 0.110 — the separation bubble acts as extra camber. **The model predicts 0.123.** At 1e7 it predicts 0.110 against a true 0.111.

This was a discriminating test rather than a formality: low Re is precisely where the model's pointwise error is worst, so returning the textbook 0.11 there was a live possibility. It reproduced the dataset's own behaviour instead.

### 4.2 The error is structured by flow condition, not concentrated in bad cases

Two monotone gradients, running the same way:

- `cl_zigzag` bottom to top quintile: 0.037 → 0.106, factor 2.7, monotone across all five bins.
- Re 1e5 → 1e7: 0.103 → 0.047, factor 2.2.

Separation bubbles live at low Re, and `cl_zigzag` measures exactly the oscillation they cause. These are almost certainly one phenomenon.

The obvious excuse does not survive: post-stall rows are 1.8× worse but only 6.5% of the data, so excluding them entirely moves overall MAE from 0.0615 to ~0.058.

**`cl_zigzag` is deterministic** — a fixed property of each sweep, invisible to the model. So this is not the model failing to fit noise. It is real signal that CST-18 + α + Re does not determine. Either the representation is too coarse to predict where the bubble reattaches, or it genuinely is not a function of these 20 inputs.

The bottom quintile at 0.037 may be the more honest headline: what the model achieves when the flow is well-behaved.

### 4.3 The GBM beats NeuralFoil on drag at mid Reynolds

At Re=1e6, 0.00221 against 0.00255; at 3e6, 0.00162 against 0.00217. Across ~120,000 rows.

NeuralFoil wins overall and nearly everywhere else, so this is the one genuinely informative cell. It is plausible: our labels come from a single consistent XFOIL protocol at exactly those conditions, while NeuralFoil generalises across a much wider training distribution.

### 4.4 The two worst airfoils have bad labels, not bad predictions

`s9104` (cl MAE 0.637) and `s9104BTE` (0.583) are roughly double the next worst.

`s9104`'s cl at Re=1e6 sits at 0.5–0.8 over its converged range; at 1e7 it starts at 1.85 and climbs to 2.8. **A jump of ~1.3 in cl between adjacent Reynolds numbers is not physics** — in the linear range Re moves cl by a few percent. A cl_max near 2.8 is implausible for a single-element section even allowing for XFOIL's known optimism about stall. `s9104BTE` shows the same at 1e7 plus a 3e6 sweep swinging 2.0 → 1.1 → 2.1 across one degree.

These are converged-but-nonphysical XFOIL solutions. The model is being penalised for failing to predict garbage.

They are also the near-duplicate pair — same section, different TE treatment — flagged as a residual fold leak. Both fail, with near-identical `cl_zigzag` (0.310, 0.325). A duplicate pair failing identically indicates the failure is systematic to the geometry, not random solver noise.

**No automated screen currently catches them** (§5.2, §5.3). This remains a manual finding.

### 4.5 `analysis_confidence` is a coarse flag, and the error it flags is partly label noise

NeuralFoil's documentation describes it as flagging queries where *"flow is sensitive or strongly out-of-distribution"* — two distinct mechanisms in one scalar, which is why every correlation computed against it came out weak.

GBM cl error by confidence bin:

| confidence | GBM cl MAE | n |
|---|---|---|
| (0.0, 0.5] | 0.1223 | 13,133 |
| (0.5, 0.8] | 0.1110 | 15,797 |
| (0.8, 0.9] | 0.0878 | 24,717 |
| (0.9, 0.95] | 0.0593 | 62,041 |
| (0.95, 0.98] | 0.0487 | 146,656 |
| (0.98, 1.0] | 0.0553 | 33,309 |

Monotone across the first five bins, then turning up again above 0.98 — whatever makes NeuralFoil maximally confident is not quite what makes the GBM accurate.

Row-level correlation is **−0.25**, i.e. 6% of variance. Both readings are true: the binned view looks like a strong relationship, the correlation says it explains very little, and within the bottom bin individual errors still range from near-zero to enormous.

**Supports:** a coarse reliability flag — below 0.9 confidence (53,647 rows, 18% of the dataset), expect roughly double the typical error.

**Important caveat.** "Sensitive" in Drela's sense means the *solution* has a steep derivative with respect to small perturbations in shape or condition. In such regions XFOIL's own answer is less trustworthy too. **The elevated error in low-confidence bins is therefore partly model error and partly target instability, and the two are not separable from the data we have.**

Separately, NeuralFoil self-reports its own failures: all 186 rows with nonphysical `nf_cd > 0.5` fall inside the 415 rows with confidence < 1e-6. The GBM has no equivalent capability.

---

## 5. Rejected approaches

Recorded with evidence, so they are not revisited blind.

### 5.1 Treating the NeuralFoil comparison as a contest

NeuralFoil was trained on XFOIL output very likely including these same UIUC sections, with a different XFOIL build, different paneling and its own retry policy. It is expected to win nearly everywhere. It is a **reference**, not a benchmark, and only the cells where it loses (§4.3) carry information.

It also inherits our coordinate-frame mismatch (§6.1), since it is fed the same fitted CST parameters — the same handicap for both models, so the comparison stays internally fair.

### 5.2 Cross-Re consistency screen

Built (`scripts/qc_cross_re.py`) specifically to catch §4.4: median |Δcl| at fixed α between adjacent Re, linear window only.

It measures something genuinely new — correlation with max `cl_zigzag` is 0.405, so not redundant — **but it fails on the airfoil it was built for.** `s9104BTE` ranks 1; `s9104` ranks 910, because its Re=3e6 sweep converged nowhere and the adjacent-pair chain breaks. Adjacent-only comparison avoids folding in two decades of legitimate drift, at the cost of going blind exactly when a rung is missing — and missing rungs correlate with broken airfoils.

Second flaw: the pairs are not commensurable. Median |Δcl| is 0.0765 for 1e5→3e5 against 0.0063 for 3e6→1e7, a factor of 12, so a raw max across pairs is essentially "how big was your low-Re jump". `n0012` scores 0.093, *above* the population median of 0.0836.

Third: `nlf1015` and the 6-series laminar sections `naca653618` / `naca654421` appear in its top 20. NLF airfoils genuinely have strong Re dependence — the laminar bucket moves with Reynolds number — so the screen may be flagging real physics.

Not promoted to `qc_polars.py`. A fixed version would rank or z-score within each pair before taking the max.

### 5.3 Convergence-based exclusion

Considered dropping airfoils with any Reynolds number that converged nowhere (50 airfoils, 3%).

Rejected on the principle the M2 manifest already states: *every criterion is geometric and a priori; nothing is excluded for hanging or failing to converge.* Excluding on convergence is selection on the outcome — choosing the population using the very solver being modelled. Train on airfoils XFOIL finds easy and the held-out error estimates performance *on airfoils XFOIL finds easy*, with no warning to a user handing the surrogate a marginal section.

A binary rule also cannot distinguish `s9104` (1 dead rung, 72 good rows, conv_frac 0.35) from `fx62k153` (4 dead rungs, 9 rows, conv_frac 0.044). `conv_frac` separates them cleanly — note the cliff between the 1st percentile (0.045) and the 5th (0.53).

Plan: carry `conv_frac` and `n_dead_re` as per-airfoil measurements without a verdict. If error rises sharply below some threshold, that becomes a documented reliability boundary, which serves a consumer better than an invisible deletion.

### 5.4 Confidence-weighted training

Rejected on the numbers in §4.5: a 2.5× spread across confidence bins with that much within-bin variance would move the headline very little while adding a dependency on a second model.

It is also wrong in principle. Since low confidence partly indicates *label* instability rather than genuine difficulty, down-weighting those rows would train the surrogate to be least accurate exactly where a designer most needs a warning.

### 5.5 Filtering or weighting by `cl_zigzag`

The gradient is monotone and the top quintile is only 2.7× the bottom — a hard-cases problem, not a corrupt-labels problem. Dropping the oscillating rows would improve the headline number by hiding the part of the physics the surrogate is worst at.

---

## 6. Known limitations

### 6.1 Coordinate-frame mismatch

`aerosandbox`'s `normalize()` rotates each section to align its chord line before fitting. The XFOIL driver sends no `NORM`, so α was measured in each file's raw frame. The CST parameters therefore describe a section rotated away from the one that produced the labels.

| \|Δθ\| | airfoils |
|---|---|
| > 0.05° | 334 |
| > 0.5° | 65 |
| > 1.0° | 30 |
| > 2.0° | 6 |

Maximum 3.67° (`stcyr234`). At 0.11/deg that is a CL offset near 0.40 for that airfoil. The affected sections are mostly 1910s–20s designs defined against a flat lower-surface datum (`eiffel385`, `daytonwrightt1`, `curtisc72`, `n22`/`n24`, `rhodesg3x`) plus NASA supercritical sections with heavy aft camber (`sc21006`, `sc21010`).

Carried as metadata, not as a feature: a model given `norm_rotation_deg` would learn to correct an artifact of two disagreeing coordinate frames rather than learn aerodynamics.

**Measured impact is second-order.** Of the 20 worst airfoils by cl MAE, only two have meaningful rotation, and 11 of 20 have their worst error at Re=1e5. Per-airfoil correlation between `fit_max_dy` and cl MAE is 0.30; between `norm_rotation_deg` and error, weaker still. **A prediction that the rotation cases would dominate the worst-error list was wrong.**

Untested: the decisive check — comparing NeuralFoil's CL at α=0 from `stcyr234`'s normalised parameters against our XFOIL CL at α=0 and at ∓3.67° — has not been run.

### 6.2 Sixteen airfoils absent

`bw050209`, `dsma523a`, `e340`, `e341`, `fx3`, `fx61140`, `fx61163`, `fx62k131`, `fx63147`, `fx69274`, `goe451`, `kenmar`, `la203a`, `marsden`, `mh150`, `strand` converged on 0 of 205 rows.

Not a thinness effect — t/c runs 4.4% to 27.9%, and four exceed 27%. Mostly not timeouts either: 65 of their 80 sweeps failed outright, only 15 timed out, so XFOIL ran to completion and found no solution at any α.

Five `fx6*` files share `point_count = 97` and three others share 101 — the same digitisation batch. `goe451` is also the second-worst CST fit in the corpus. Surface quality is the working hypothesis, untested.

The data card reports 88.6% row convergence; "16 airfoils produced nothing at all" is a different and more useful fact for a consumer and should be added.

### 6.3 Near-duplicate geometries across folds

`naca0012` / `n0012`, `s9104` / `s9104BTE`, `goe802a` / `goe802b` and similar pairs are near-identical sections under different names and can land in different folds. Grouping by filename does not catch this. The effect inflates the reported numbers; it has not been measured. Week 3.

### 6.4 Other

- Three independent single-output models. cl and cm are physically coupled — the cm feature importances are led by the aft-most CST weights `l7`, `u7`, `l6`, *ahead of* α, which is aerodynamically correct for quarter-chord moment — and a multi-output model could exploit that coupling.
- No hyperparameter search. Tree counts wander 1216–4002 across folds while MAEs barely move, suggesting a broad flat optimum and limited headroom from tuning.
- `results/m3_neuralfoil_ref_v1.md` omits the confidence-threshold agreement rates, which print to stdout only. Any agreement figure must beat 0.886 — the converged base rate — to mean anything.

---

## 7. Week-2 decisions this creates

1. **Fold noise is ±0.003 on cl.** Any MLP-vs-GBM difference below that is not a result.
2. **Input standardisation is required for the MLP.** CST weights are O(0.1), α is O(10), log₁₀(Re) is O(6). Trees are invariant to this; a network is not.
3. **Do not filter or weight by `cl_zigzag`, confidence, or convergence.** All three rejected above, on evidence.
4. **Test multi-output.** One network predicting cl, cd and cm jointly, against three separate heads.
5. Carry `conv_frac` and `n_dead_re` into the dataset as per-airfoil metadata.

## 8. Open items

- `stcyr234` alignment check (§6.1)
- Near-duplicate leak measurement (§6.3)
- Data card additions: the 16 dead airfoils, `norm_rotation_deg` population, `conv_frac`
- Convergence classifier — same pipeline, binary target, all 333,740 rows. Note that in a timed-out sweep, unconverged rows above the hang are *unattempted* rather than failed and must be masked, or the classifier learns the timeout.
