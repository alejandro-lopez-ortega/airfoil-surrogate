# M3 — A surrogate for XFOIL: results

**Period:** 14 Sep – 4 Oct 2026 (three weeks)
**Data:** v2 (`docs/DATA_CARD_v2.md`): 1,625 airfoils, 1,609 of them with converged rows; 295,326 rows
**Shipped model:** `mlp_tuned`, a 5 × 1024 MLP, raw output, no clamp
**Main results:** `results/m3_models_v2.md` (generated at `ba961b0`), `results/m3_mlp_tuned_v2.md` (`eb553d2`), `results/m3_leak_v2.txt`
**Written:** 2026-09-29; §3.5 updated 2026-09-30 with the frame check. Week 1's summary is `results/m3_week1_summary.md`, with dated corrections.

---

## 1. Summary

A multilayer perceptron predicts XFOIL's lift, drag and moment coefficients from 18 Kulfan (CST) shape parameters, the angle of attack and the Reynolds number. Every model trained here is scored on airfoils it never saw, by five-fold cross-validation grouped by airfoil. All of them are scored on the same 295,326 held-out rows, and so is NeuralFoil, a published network, as a reference.

| model | cl | cd | cm | log₁₀ cd |
|---|---|---|---|---|
| floor: mean polar per (Re, α), no geometry | 0.1953 | 0.006062 | 0.04144 | 0.0996 |
| linear: floor + a shift linear in the 18 CST weights | 0.08509 | 0.005923 | 0.01321 | 0.09258 |
| GBM (LightGBM, untuned) | 0.06056 | 0.003298 | 0.0106 | 0.05351 |
| MLP v0 (3 × 256, untuned) | 0.03998 | 0.002503 | 0.005373 | 0.04198 |
| **MLP tuned (5 × 1024): shipped** | **0.0337** | **0.00191** | **0.004488** | **0.0341** |
| NeuralFoil `large`: a reference, not a contest | 0.0331 | 0.0019 | 0.004933 | 0.0335 |

Mean absolute error; cd in original units. Source: `results/m3_models_v2.md`.

- **0.034 in cl is the lift change from about 0.3° of α** at 0.11/deg.
- **The shipped model removes 83% of the floor's cl error.** Thin-airfoil theory alone, the linear row, removes 56%.
- **It beats the GBM in every fold, by 7–10 times the noise bar** (paired on the same airfoils: −0.0286, −0.0282, −0.0268, −0.0290, −0.0217 against a bar of 0.003).
- **It matches NeuralFoil:** cl within 2%, cd within 1%, cm 9% better, from about 1,000 training airfoils per fold.
- **The near-duplicate leak is negligible:** +0.0003 on cl (§5).
- **Its worst airfoils have likely causes** (§3.2): suspect labels, rare shapes, poor geometry fits, oscillating polars, and a mismatch between the frame of the shape inputs and the frame of α, now measured at about 3° on the worst case (§3.5).

**Definition of done:** LightGBM baseline ✔ · MLP ✔ · held-out error on cl, cd and cm with an airfoil-grouped split ✔ · benchmarked against NeuralFoil and XFOIL truth ✔ · written up in the repo ✔ (this document).

---

## 2. Method

**Data.** Data v2: 1,625 UIUC airfoils × 5 Reynolds numbers (1e5 to 1e7) × 41 angles (−5° to 15°), computed with XFOIL 6.99. Models train and score on converged rows only: 295,326 rows from 1,609 airfoils, since 16 converged nowhere. v2 is v1 minus three airfoils whose files leave long stretches of chord with no points (§3.7).

**Inputs (20).** 18 CST parameters (8 weights per surface, a leading-edge weight, trailing-edge thickness), fitted by least squares with AeroSandbox 4.2.8. It is NeuralFoil's own input representation. Fit residual (week 1, over v1's 1,628 airfoils): median 6.1e-4 chord, 99th percentile 5.0e-3. Plus α and log₁₀ Re.

**Targets (3).** cl, log₁₀ cd, cm. Drag spans two orders of magnitude, so it is trained on the log and reported in original units.

**Split.** Five folds grouped by airfoil, seeded and frozen in `configs/m3_folds_v1.csv`, so every airfoil is scored by a model that never saw it. Early stopping watches a validation set carved from the training folds, also by airfoil. Every model trained here (floor, linear, GBM, MLPs) runs through one harness (`scripts/cv_harness.py`): the same split, the same validation carve-out, the same scorer. NeuralFoil is scored on the same rows by `scripts/eval_neuralfoil.py`. Moved into the harness, the GBM reproduced all 15 of week 1's tree counts exactly, and its MAEs to 1e-6.

**Baselines.**
- *Floor:* the mean polar per (Re, α) over the training airfoils. It carries everything about a polar except geometry.
- *Linear:* the floor plus a least-squares shift linear in the 18 CST weights. It is thin-airfoil theory written as a baseline: the camber line is linear in the CST weights, and α_L0 and cm_ac are linear functionals of the camber line.

**Models.**
- *GBM:* LightGBM, one model per target, early stopping, never tuned.
- *MLP:* one network with three outputs. Inputs and targets are standardised with statistics from the training airfoils only, fold by fold. SiLU activations, AdamW, learning rate 1e-3 (constant), batch 1024, MSE loss; early stopping on validation MAE with patience 30, best weights restored.
  - *v0:* 3 × 256, weight decay 1e-4, ~138k parameters.
  - *Tuned:* 5 × 1024, weight decay 1e-2, ~4.2M parameters. Chosen by a 30-run sweep on fold 0's training and validation data only (`results/m3_mlp_sweep_v2.csv`); the sweep never loaded fold 0's test rows.
- *NeuralFoil `large`:* the same CST parameters, Ncrit 9.

**The noise bar.** A difference in cl MAE under **0.003** is not a result. The bar is the larger of week 1's fold-to-fold spread and twice MLP v0's seed-to-seed standard deviation (0.00092 on data v2, five seeds on fold 0). Paired comparisons also report all five per-fold differences.

---

## 3. Findings

### 3.1 How much of a polar the geometry explains

Share of the floor's error each model removes (from `results/m3_models_v2.md`):

| | cl | cd | cm |
|---|---|---|---|
| linear | 56% | 2% | 68% |
| GBM | 69% | 46% | 74% |
| MLP tuned | 83% | 68% | 89% |

- **Thin-airfoil theory alone removes more than half of the floor's cl error and two thirds of its cm error, but almost none of its drag error.** Lift and moment are first-order in the camber line; drag is not first-order in geometry at all. The nonlinear models do all the drag work.
- **The linear model passes its own physics check.** It removes 66% of the floor's cl error at Re = 1e7 and 31% at 1e5. Thin-airfoil theory holds at high Re and fails where separation bubbles dominate, which is what it predicts about itself.
- **The GBM captured mostly the first-order part.** Its signed errors correlate more with the linear model's (cl 0.61, log₁₀ cd 0.65) than with any MLP's; the MLPs correlate with the linear model at only 0.37–0.43 on cl. Week 1's "the GBM removes two thirds of the floor's error" was mostly thin-airfoil theory.
- **Every model gets the lift-curve slope right.** Median slopes are within 0.003 of the truth at every Re for every model, and the tuned MLP's within 0.0011. At 1e5 the true slope is 0.1206/deg, above the inviscid 0.110 because the separation bubble acts as extra camber. The tuned MLP predicts 0.1217 there rather than collapsing to theory.

### 3.2 Where the error lives

Shipped model, cl MAE by condition (`results/m3_mlp_tuned_v2.md`):

| cut | | | | | |
|---|---|---|---|---|---|
| **Re** | 1e5 **0.0486** | 3e5 0.0332 | 1e6 0.0312 | 3e6 0.0291 | 1e7 **0.0269** |
| **cl_zigzag quintile** | **0.0208** | 0.0253 | 0.0290 | 0.0375 | **0.0559** |
| **oscillating** (cl_zigzag > 0.148) | no: 0.0283 (240,407 rows) | yes: 0.0574 (54,919) | | | |
| **post-stall** | no: 0.0311 (276,216) | yes: 0.0712 (19,110) | | | |
| **converged via** | march: 0.0335 (287,291) | cold retry: 0.0422 (8,035) | | | |

- **The error follows the flow, as it did in week 1.** It is 1.8× higher at 1e5 than at 1e7, and 2.7× higher on the most oscillating fifth of rows (binned by their polar's cl_zigzag) than on the smoothest. Both point at separation bubbles. At every Re, the shipped model's error is 48–62% of the GBM's on the same rows.
- **Post-stall rows are the hardest single condition** (2.3× the rest), but they are 6.5% of the rows; without them the headline would be 0.0311.
- **Drag error is flat in relative terms:** log₁₀ cd MAE is 0.030–0.038 at every Re, so the absolute drag error scales with the drag itself. cm tracks cl, from 0.0061 at 1e5 to 0.0037 at 1e7.
- **Cold-retry rows are 26% worse** (the GBM's gap was 16% in week 1). They are 2.7% of the rows, so they barely move the headline.
- **The folds agree:** 0.0325 to 0.0356.

**The 20 worst airfoils**, grouped by their most likely cause. Two groups have a checked diagnosis: the suspect labels (week 1) and the α-frame mismatch, measured on its largest case, `stcyr234` (§3.5). The others are consistent with the evidence shown, not proven. Some fit more than one group: `s9104`, `s9104BTE`, `goe440`, `dbln526` and `rhodesg36` also have oscillating polars.

| likely cause | airfoils | cl MAE |
|---|---|---|
| suspect labels (week 1 §4.4) | `s9104BTE`, `s9104` | 1.10, 0.77 |
| α-frame mismatch (§3.5) | `eiffel385`, `stcyr234`, `n24`, `rhodesg36`, `sc21006` | 0.19–0.25 |
| extrapolation on a rare shape (§3.4) | `fx62k153`, `goe440` | 0.57, 0.38 |
| poor geometry fit: two of the corpus's ten worst CST fits | `goe481`, `dbln526` | 0.23, 0.21 |
| oscillating polars (cl_zigzag 0.16–1.00, all above 0.148) | `fx74cl5140` (1.00: a pure sawtooth), `fx77w270`, `goe462`, `n2h15`, `fx77w270s`, `fx77w258`, `ah81k144wfKlappe`, `bacj`, `l1003` | 0.17–0.26 |

### 3.3 The models fail on different rows

Signed cl-error correlations (`results/m3_models_v2.md`): GBM with either MLP 0.40–0.46; NeuralFoil with any of them 0.39–0.49. Different model classes share only about a fifth of their error variance. Even MLP v0 and the tuned MLP correlate at only 0.68.

- **Week 1's §4.2 was overstated.** If most of the error were signal the 20 inputs cannot determine, every model would fail on the same rows. They don't, and a better model on the same inputs halves the GBM's error on oscillating polars (0.1076 → 0.0574). A dated correction is under the title of the week-1 summary.
- **An ensemble has room.** A seed ensemble of the tuned MLP is the obvious next test (§6).
- **Averaging with a much worse model does not pay.** The GBM averaged with the tuned MLP (its clamped variant, in the source table) scores 0.0409, worse than the MLP alone (0.0337), though it halves the single largest cl error (1.72 → 0.89).

### 3.4 Extrapolation: rare shapes and rare flow regimes

Flexible models fail when asked about a shape or a flow condition that is rare in their training data, and nothing in the output says so.

- **`fx62k153`: a rare but physical shape.** cl MAE: linear 0.091, but every flexible model around 0.5 (GBM 0.49, MLP v0 0.70, tuned 0.57, NeuralFoil 0.52). The CST fit is excellent (fit_max_dy 5.3e-4) and the label plausible. The lower surface rises above the chord line aft of about 75% chord: heavy aft loading. Thin-airfoil theory handles aft camber linearly, so the linear model extrapolates along the one direction where the physics is linear, while the flexible models meet an unusual combination of inputs and overreact. Overlay: `results/figs/cst_overlay_fx62k153.png`.
- **`goe531` at Re = 1e5: a rare flow regime.** Its geometry is ordinary by every screen. Its polar never drops below cd 0.135 and has no drag bucket: most likely a separated-flow solution outside what XFOIL's boundary-layer method is valid for. MLP v0 predicted cd up to 1.24 there (true maximum 0.18); tuning brought that down to 0.26.
- **`goe440`: unstable, not just wrong.** Its cl MAE went 0.735 (v1, MLP v0) → 0.106 (v2, MLP v0) → 0.376 (v2, tuned), with its geometry unchanged. On out-of-distribution inputs, one run's number is not a measurement.
- **The output clamp was measured and not shipped.** Clipping each prediction to the training range makes no measurable difference to the headline (cl 0.0337 either way) and bounds the worst cases (`goe531`'s largest cd: 0.261 → 0.252). But it makes a wrong prediction look plausible instead of fixing it, which hides exactly the failures a confidence signal should flag. It stays available as a caller-side guard.
- **Distance from the training data goes with error.** Airfoils with no near neighbour in another fold (none within 0.005 chord) have cl MAE 0.0378, against 0.0337 overall (§5). That agrees with week 2's tail diagnostics, where error rank-correlated with input distance (GBM +0.59, MLP v0 +0.63; v1, fold 0). It is evidence for input distance as a confidence signal, though not yet the test that matters: whether it ranks errors.

### 3.5 The α-frame mismatch now shows

`fit_cst.py` rotates each section to lay its chord line flat before fitting it; XFOIL ran each file as drawn. So for a rotated file, the CST parameters describe one frame and α is measured in another. Week 1 found this second-order for the GBM: two of its 20 worst airfoils had a meaningful rotation.

For the shipped model it is not second-order. Five airfoils whose frames differ by more than 2° are among its 20 worst (week 1 counted six such airfoils in the corpus):

| airfoil | rotation | cl MAE | lift offset at 0.11/deg |
|---|---|---|---|
| `stcyr234` | 3.67° | 0.233 | 0.40 |
| `eiffel385` | 2.98° | 0.245 | 0.33 |
| `sc21006` | 2.65° | 0.186 | 0.29 |
| `rhodesg36` | 2.29° | 0.211 | 0.25 |
| `n24` | 2.18° | 0.233 | 0.24 |

Their errors are 58–97% of the offset a constant α error of that size would produce, and their CST fits are ordinary (fit_max_dy 0.0003–0.0018, against a week-1 corpus median of 0.0006).

**Measured on `stcyr234`, the largest rotation** (`scripts/frame_check.py`, `results/m3_frame_check_v2.txt`). NeuralFoil was given the same chord-flat shape as the models. At every Reynolds number, its cl polar lines up with XFOIL's only after sliding it 2.65–3.45° along α (mean 3.0°), and the slide cuts their mismatch 5–17-fold:

| Re | best slide | mismatch after the slide | mismatch with no slide |
|---|---|---|---|
| 1e5 | −2.65° | 0.0343 | 0.4175 |
| 3e5 | −3.45° | 0.0144 | 0.2427 |
| 1e6 | −3.30° | 0.0346 | 0.1894 |
| 3e6 | −2.75° | 0.0375 | 0.2155 |
| 1e7 | −3.05° | 0.0203 | 0.2626 |

Mean |cl difference| over NeuralFoil's linear range, α −2° to 4°.

- **The mismatch is real, and it is nearly all of NeuralFoil's disagreement with XFOIL on this airfoil.** Once slid, the two agree to 0.014–0.038, the size of NeuralFoil's typical error away from stall (0.029 on pre-stall rows, `results/m3_models_v2.md`). The tuned MLP has the same inputs, so the same offset applies to it.
- **Direction:** XFOIL's polar sits to the left of NeuralFoil's: it reaches each cl about 3° earlier. As drawn, the section is pitched nose-up, so XFOIL saw more incidence than the nominal α.
- **Size:** about 80% of the 3.67° rotation. The remaining ~0.6° is this airfoil's NeuralFoil-to-XFOIL difference: NeuralFoil's own error, the CST fit, or the XFOIL settings behind NeuralFoil's training data. One airfoil cannot separate them.
- **The other four are inferred** from the size of their errors, not measured.

As the model improved, an error the inputs cannot explain became a larger share of what remains: the shape inputs describe the chord-flat section, while the labels' α is measured in the file's own frame.

**A fix for M4:** give the model the incidence the chord line actually saw: the file's α plus the chord line's nose-up pitch, taken from the recorded rotation (`norm_rotation_deg`) with its sign checked. That keeps the shape inputs in the frame NeuralFoil expects. `stcyr234` is the sign test: its corrected α must be the file's α plus 3.67°, not minus. The gain will be concentrated on the 30 airfoils rotated by more than 1° (week 1 §6.1); how much the headline moves is M4's measurement.

### 3.6 NeuralFoil: a reference, not a contest

NeuralFoil was trained on XFOIL output that very likely includes these sections, with a different XFOIL build and paneling. `s9104` is concrete, though not proof: every single model here scores 0.55–1.19 on it and NeuralFoil 0.07. The simplest explanation is that NeuralFoil saw these suspect polars in training.

On identical rows (`results/m3_models_v2.md`):

- **Overall:** the tuned MLP is within 2% on cl (0.0337 against 0.0331), within 1% on cd (0.00191 against 0.00190) and 9% better on cm (0.00449 against 0.00493). The two differ by less than the noise bar in every fold.
- **By Reynolds number, only one gap clears the noise bar:** NeuralFoil is better at 1e5 (0.0449 against 0.0486). Elsewhere the two are within 0.0023 of each other, the MLP slightly ahead at 1e6 and 3e6, NeuralFoil at 3e5 and 1e7.
- **By condition:** the tuned MLP is 28% better post-stall (0.0712 against 0.0995). They are equal on non-oscillating polars (0.0283 against 0.0284); NeuralFoil is 7% better on oscillating ones (0.0535 against 0.0574).

### 3.7 A data defect, found by a model: v1 → v2

Week 2's first five-fold MLP run on v1 predicted a drag coefficient of 5.5 × 10¹¹ for `b707b` (true 0.164), and the overall cd MAE came out at 4.85 × 10⁷. The cause was the geometry. `b707b`'s file has 31 points and nothing between 60% chord and the trailing edge, so the CST fit invented a hump 1.05 chords high where the file has no data, and XFOIL's spline invented its own shape there too. `b707c` (nothing aft of 70% chord; the fitted surfaces cross at 78%) and `e49` (a 34%-chord interior gap) had the same defect.

**No earlier check could see it.** The fit residual is measured only at the file's own points. The thickness audit interpolates straight across a gap. The multi-element screen breaks a contour at 10× the file's own point spacing, so it catches gaps in densely digitised files and misses uniformly sparse ones.

**The fix is geometric and a priori**, like every other exclusion: a terminal-gap screen (more than 0.15 chord with no point before the trailing edge) and an interior-gap screen (more than 0.25). There are two screens because a gap that runs to the trailing edge is extrapolation for a CST fit, whose class function vanishes there; it does about ten times the damage of an interior gap of the same size. v2 is v1 minus those three airfoils, with no new XFOIL run (data card v2 §5.1).

**Effect:** MLP v0's cl MAE went from 0.0429 to 0.0400 and its cd back to 0.00250; the GBM barely moved (0.0615 → 0.0606). These v1 → v2 deltas are not paired, because removing airfoils redrew every fold's validation set.

---

## 4. Rejected approaches

Recorded with the evidence, so they are not revisited blind.

**Week 1** (details in `results/m3_week1_summary.md` §5)

- **Treating NeuralFoil as a contest:** it very likely trained on these sections (§3.6).
- **A cross-Re consistency screen for bad labels:** it ranks `s9104BTE` first but `s9104` 910th, because `s9104`'s missing Re rung breaks the chain of adjacent comparisons.
- **Excluding airfoils on convergence:** that is selection on the solver's own outcome, and the held-out error would then describe only the airfoils XFOIL finds easy.
- **Confidence-weighted training:** NeuralFoil's confidence explains 6% of the GBM's row-level error variance, and down-weighting sensitive rows would make the surrogate least accurate exactly where a designer most needs a warning.
- **Filtering or weighting by cl_zigzag:** it would improve the headline by hiding the physics the surrogate is worst at.

**Week 2**

- **Stopping on validation MSE.** One airfoil (`b707b`, 128 standard deviations out) was 43% of the stopping criterion. Stopping moved to validation MAE, the reported metric; the training loss stayed MSE.
- **One screen on the largest gap.** Terminal and interior gaps differ about tenfold in the damage they do (data card v2 §5.1), so a single cut conflates two mechanisms.
- **The clamp as the default** (§3.4) and **averaging the GBM with the MLP** (§3.3).
- **Sweep choices** (`results/m3_mlp_sweep_v2.csv`):
  - Width 2048 was 2.2% better than 1024, inside the 5% seed-noise band, at 4× the parameters.
  - Learning rate 3e-3 was erratic and blew up once.
  - A plateau learning-rate schedule gained 1.4%, within noise.
  - Depth 2 was 17% worse and blew up on drag (cd 1.02).
  - Depth 5 beat depth 3 by 8.7–10% over three seeds each; every depth-5 seed was better than every depth-3 seed.

---

## 5. Limitations

- **A surrogate of XFOIL, not of reality.** Every label is XFOIL's answer at Ncrit 9, Mach 0 and 160 panels, with XFOIL's weaknesses: the low-Re oscillation (data card §7.4) and non-physical converged solutions (`s9104`, `goe531`).
- **Near-duplicate airfoils: measured, negligible.** 81 of 1,609 airfoils have a twin within 0.002 chord in another fold. The closest pairs include one section filed under two names (`nacam3`/`m3`, `n642415`/`naca642415`, `sc20714`/`nasasc2-0714`). Leaving them out moves the shipped model's cl MAE from 0.0337 to 0.0340, a tenth of the noise bar. (`results/m3_leak_v2.txt`)
- **The headline holds for shapes like the corpus.** A quarter of the airfoils (417) have a near neighbour within 0.005 chord in another fold. The 81 copies above are among them, but most are relatives: different sections of the same family. Without all 417, cl MAE is 0.0378: a shape with no near neighbour in another fold runs about 12% worse. For the relatives that is not a leak, but it is the honest expectation for a novel design.
- **The α-frame mismatch** (§3.5): measured at about 3° on `stcyr234`, and the likely cause of cl errors of 0.19–0.25 on four more early and supercritical sections. A fix is identified, not applied.
- **Labels no screen catches.** `s9104` and `s9104BTE` remain a manual finding.
- **No confidence signal and no clamp.** Extrapolation fails silently (§3.4).
- **Reproducibility.** The MLP pipeline is bit-reproducible on the development machine. LightGBM is not bit-for-bit from run to run: tree counts reproduce exactly, MAEs to about 1e-6. M4's "a clean clone reproduces M3" check needs that tolerance, not equality.
- **Hyperparameters were chosen non-nested**, on fold 0's validation split, whose training airfoils are other folds' test airfoils. The effect is far below the noise, but it is stated.
- **Depth beyond 5 is untested.** The sweep's winner sits on the edge of its grid, where the 30-run budget stopped.
- **v1 → v2 comparisons are not paired** (§3.7). Every comparison within v2 is.
- **Sixteen airfoils converged nowhere**, so the model has never seen those sections.

---

## 6. Open, handed on

Roughly in order of value:

1. **A confidence signal**, the main open question. Candidates are input distance (evidence in §3.4), an out-of-range flag, seed-ensemble spread and a convergence head, judged by whether each ranks errors.
2. **Fix the α frame** and rerun (§3.5); `stcyr234` is the sign test.
3. **A seed ensemble** of the tuned MLP, for accuracy (§3.3) and for the spread candidate above, in one experiment.
4. **Residual learning on floor + linear:** let the flexible model learn only the correction to thin-airfoil theory, so it degrades toward theory on unfamiliar shapes (`fx62k153`, `goe440`).
5. **Joint vs independent heads**, the last untested week-2 decision. The only evidence so far, from per-target early stopping, suggests a few percent at most.
6. **The representation:** points as features; a regularised CST refit.
7. **Depth beyond 5.**
8. **Predicted-polar smoothness**, which matters for gradients and plots at M5.
9. **A convergence classifier**, with timed-out rows masked.
10. **Data card v2 additions:** the drag floor at low Re, the 16 airfoils that converged nowhere, `conv_frac` and `n_dead_re`, the α frame, and sections filed twice.
11. **M4 plumbing:** the cause of LightGBM's run-to-run variation; validation membership by a per-airfoil hash, so dataset edits stop redrawing it; `analyze_cv`'s worst-Re column; DVC for the prediction files.

---

## 7. Artifacts

| file | what |
|---|---|
| `results/m3_models_v2.md` | every model on identical rows: headline, per fold, correlations, by Re, oscillation and post-stall, slopes, named airfoils (generated at `ba961b0`) |
| `results/m3_mlp_tuned_v2.md` | the shipped model, stratified, and its 20 worst airfoils (generated at `eb553d2`) |
| `results/m3_leak_v2.txt` | the near-duplicate check |
| `results/m3_frame_check_v2.txt` | the α-frame check on `stcyr234` |
| `results/m3_mlp_sweep_v2.csv` | the 30-run sweep |
| `results/m3_oof*_v2.parquet` | out-of-fold predictions, one file per model trained here; NeuralFoil's are in `results/neuralfoil_v1.parquet` |
| `results/m3_week1_summary.md` | week 1, the GBM baseline, with dated corrections |
| `results/m3_gbm_v1.md`, `results/m3_neuralfoil_ref_v1.md` | week-1 reports (`7a24491`, `4cfd396`) |
| `results/figs/cst_overlay_fx62k153.png` | the `fx62k153` overlay |
| `configs/m3_folds_v1.csv` | the frozen folds |
| `docs/DATA_CARD_v2.md` | data v2 |

Scripts: `cv_harness.py` (split, floor, scoring), `run_cv.py` (the models trained here), `train_mlp.py`, `sweep_mlp.py`, `compare_models.py`, `analyze_cv.py`, `eval_neuralfoil.py`, `leak_check.py`, `frame_check.py`.
