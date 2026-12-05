# Data Card — UIUC/XFOIL Airfoil Polar Dataset v2

> **v2 in one paragraph.** v1 minus three airfoils — `b707b`, `b707c`, `e49` —
> whose coordinate files leave long stretches of chord with no points, so that
> both XFOIL's spline and any geometry fit invent the shape there. Two new
> geometric, a-priori screens remove them (§5). **No new XFOIL run:** every row
> in v2 is v1's row (§4.1). Every statistic in this card was recomputed on v2
> with `scripts/card_stats.py`, which first reproduces v1's published figures
> from v1's own files; the §7.3–7.4 figures in v1's card did not reproduce and
> are corrected here (§7.10).

---

## 1. Dataset Summary

| | |
|---|---|
| **Name** | UIUC/XFOIL Airfoil Polar Dataset v2 |
| **Version** | 2.0 — v1 restricted to `configs/airfoils_m2_v2.txt` (§4.1) |
| **Published** | 2026-09-24 |
| **Rows** | 333,125 |
| **Grain** | one row per (airfoil, Reynolds number, angle of attack) |
| **Airfoils** | 1,625 (from 1,665 UIUC files; 40 excluded, §5) |
| **Reynolds numbers** | 1×10⁵, 3×10⁵, 1×10⁶, 3×10⁶, 1×10⁷ |
| **Angle of attack** | −5° to +15°, step 0.5° (41 values) |
| **Files** | none of its own — v1's three CSVs restricted to the v2 manifest (§3) |
| **Format** | CSV |
| **License** | The generated dataset (XFOIL polars, CST fits) is released under CC BY 4.0. It covers what this project computed and grants no rights in the source geometry. Two upstream components have their own terms:<br><br>- **Source geometry** comes from the UIUC Airfoil Coordinates Database (M. Selig, UIUC Applied Aerodynamics Group). The coordinate files are not under any license. They are redistributed in `data/raw/uiuc/` with Prof. Selig's permission (December 2026) so that this dataset can be reproduced; for any other use, obtain them from the database. See `NOTICE`. No LSAT wind-tunnel data was used — this dataset is entirely computational.<br>- **XFOIL 6.99** (M. Drela and H. Youngren, Massachusetts Institute of Technology) is distributed under the GNU GPL. The GPL governs XFOIL's source and binaries; it does not extend to data produced by running it. XFOIL was used as an unmodified tool and is not redistributed here, so no GPL obligation attaches to this dataset. Reproducing it requires building XFOIL separately (§4). |
| **Repository** | https://github.com/alejandro-lopez-ortega/airfoil-surrogate |
| **Contact** | Alejandro Lopez Ortega alopezor@protonmail.com |
| **Citation** | @dataset{runm2_v2,<br>  author  = {Alejandro Lopez Ortega},<br>  title   = {UIUC/XFOIL Airfoil Polar Dataset v2},<br>  year    = {2026},<br>  version = {2.0},<br>  url     = {https://github.com/alejandro-lopez-ortega/airfoil-surrogate},<br>  note    = {Geometry from the UIUC Airfoil Coordinate Database;<br>             coefficients computed with XFOIL 6.99}<br>} |

**One-paragraph description.** Viscous two-dimensional aerodynamic
coefficients for 1,625 airfoil sections from the UIUC Airfoil Coordinate
Database, computed with XFOIL 6.99 across five Reynolds numbers and 41 angles
of attack. Each row carries lift, drag, pressure drag and moment coefficients,
transition locations, and an explicit convergence flag. Companion files record
per-sweep provenance and per-sweep quality statistics. The dataset is intended
as training data for a fast surrogate model of XFOIL, not as a source of
experimental truth. It is v1 with three sections removed whose geometry is
undefined over part of the chord.

---

## 2. Motivations and Intentions

**Purpose.** Built to support a learning project on surrogate modeling of  
aerodynamic solvers, and because no public XFOIL polar dataset covers the  
UIUC corpus across a Reynolds grid with explicit convergence labels.

**Intended use.** Training and evaluating surrogate models that predict
XFOIL's output from airfoil geometry, Reynolds number and incidence; for
conceptual design in the low-to-mid Reynolds regime (UAV, RC, general
aviation).

**Suitable uses**
- Learning the mapping (geometry, Re, α) → (CL, CD, CM)
- Learning *where XFOIL fails* — the convergence flag is a first-class label
- Benchmarking against published surrogates (e.g. NeuralFoil)

**Unsuitable uses**
- **As experimental truth.** Every value is XFOIL's answer, not a measurement.
  No wind-tunnel data was used at any point.
- **Post-stall aerodynamics.** XFOIL's integral boundary-layer formulation is
  not valid in separated flow. See §7.
- **Structural or three-dimensional analysis.** Purely 2-D, inviscid-plus-BL.
- **Any Reynolds number, Mach number, or Ncrit outside the fixed grid.** Mach
  is 0 and Ncrit is 9 throughout; neither is a variable in this dataset.

---

---

## 3. Files and Schema

**v2 has no files of its own.** It is the three v1 files restricted to the
airfoils named in `configs/airfoils_m2_v2.txt` (§4.1). Schema, grain and joins
are v1's, unchanged. The row-count invariant below holds for v2 exactly:
1,625 × 5 × 41 = 333,125.

Three files, joined on `(airfoil, re)`:

| file | grain | contents |
|---|---|---|
| `m2_polars_v1.csv` | (airfoil, re, alpha) | what XFOIL returned |
| `m2_polars_v1_meta.csv` | (airfoil, re) | how it was obtained |
| `qc_m2_polars_v1.csv` | (airfoil, re) | what the polar looks like |

### 3.1 Rows file

| column | type | measurement / judgment | notes |
|---|---|---|---|
| `airfoil` | str | key | UIUC filename |
| `re` | float | key | |
| `alpha` | float | key | degrees |
| `mach` | float | provenance | 0.0 throughout |
| `converged` | bool | **measurement** | α present in XFOIL's polar file |
| `converged_via` | str | measurement | `march` or `cold_retry`; null if not converged |
| `sweep` | str | provenance | `up` or `down` — which half of the split sweep |
| `n_panels` | int | provenance | 160 throughout |
| `cl`, `cd`, `cdp`, `cm` | float | measurement | NaN when not converged |
| `top_xtr`, `bot_xtr` | float | measurement | transition x/c |
| `top_trans_idx`, `bot_trans_idx` | float | **artifact** | panel index of transition; see §7.6 |
| `timed_out` | bool | provenance | whole sweep hit the 10 s cap |
| `exit_code` | int | provenance | recorded, **not** used to decide success |
| `runtime_s` | float | provenance | |
| `name_sanitized` | bool | provenance | leading T/F stripped from the name line |
| `error` | str | provenance | last line of traceback; null normally |

**Row count is invariant by construction.** Every requested α produces a row —
converged, unconverged, timed out, or raised. No case is ever silently
dropped, so `len(rows) == n_airfoils × n_re × n_alpha` is a real check.

### 3.2 Meta file

One row per sweep: `iters`, `ncrit`, `n_panels`, `geometry`, `xfoil_bin`,
`n_requested`, `n_converged`, `n_retry_attempted`, `n_retry_recovered`,
`n_retry_timeouts`, `retry_runtime_s`, `stderr_tail`, `timed_out`,
`comments_stripped`.

### 3.3 QC file

Per-sweep statistics. **Measurements only — no verdicts, no thresholds.**

| column | definition |
|---|---|
| `n_converged`, `conv_frac` | |
| `a_min_conv`, `a_max_conv` | α range actually achieved |
| `cl_max`, `a_clmax` | **valid as a stall value only when `a_clmax < a_max_conv`** (§7.2) |
| `rows_above_peak` | converged points beyond the peak; the loader derives `post_stall` from this |
| `valley_depth` | `max( min(left running max, right running max) − CL )` |
| `slope_linear`, `slope_n_fit`, `slope_r2` | dCL/dα over −2…4°; **always read with R²** (§7.3) |
| `cd_min`, `alpha_cd_min` | |
| `n_cd_sign_changes` | sign changes in `diff(CD)`; 1 for a unimodal polar |
| `cl_zigzag`, `cl_zigzag_amp` | period-2 oscillation at the α grid spacing (§7.4) |
| `cd_zigzag`, `cd_zigzag_amp` | |

---

---

## 4. Provenance

**Source geometry.** UIUC Airfoil Coordinate Database, 1,665 `.dat` files,
retrieved 2026-08-17. https://m-selig.ae.illinois.edu/ads/coord_database.html

**Solver.** XFOIL 6.99, built from source with `-fdefault-real-8 -std=legacy`
(double precision). **Not** a distribution package binary — the single-precision
build was found to differ materially during development.

**Fixed parameters** — every one a deliberate decision, not a default:

| parameter | value | rationale |
|---|---|---|
| Panel count | **160** | 0/20 hangs at N=160 vs 3/20 at 200/260/320. Median CL spread across N is 0.0017, 0.07% of the CL range. Never varied within the dataset, never used as a retry lever. |
| `Ncrit` | **9** | Standard "average wind tunnel" value. Verified explicit: setting it did not move the preflight reference (0.5580 both ways). |
| `ITER` | **200** | XFOIL's own default is 10; 200 materially changes what "converged" means. |
| Mach | **0** | Incompressible. |
| α grid | −5…15, step 0.5 | §7.2 explains why the ceiling was not raised. |

**Sweep protocol.** `ASEQ 0 15` → `INIT` → `ASEQ −0.5 −5`. Both halves march
*outward* from α = 0 with an explicit reinitialisation between them.
Convergence on the development set rose from 65.4% to 76.1% on this change
alone — several sections went from 0% to 100%.

**Retry.** Contiguous runs of failed α are retried with a cold single-α start.
The retry corrects the *convergence label*, not the underlying physics — a
point that only converges cold is not more trustworthy, it is merely recorded.

**Timeouts.** 10 s per sweep, 3 s per retry. The sweep timeout is a
*scheduling* parameter: one hang holds a worker for its full duration.

**Reproduction.**
```
uv run scripts/build_manifest.py
uv run scripts/run_batch.py --airfoils configs/airfoils_m2.txt \
    --re 1e5 3e5 1e6 3e6 1e7 --workers 20 --out data/processed/m2_polars_v1.csv
uv run scripts/qc_polars.py --rows ... --out ...
```
Generated 2026-09-10 at commit 6ed05a2be7c960f2c77f2749b83b98258a92a0d3. Wall time 864.6 s on 20 threads.
The dataset is gitignored and regenerable; the manifest and the commands are
in version control.

### 4.1 Derivation of v2

**No XFOIL run was made for v2.** It is v1's rows, meta and QC restricted to
`configs/airfoils_m2_v2.txt`. `build_manifest.py` asserts that this manifest is
a strict subset of `configs/airfoils_m2.txt` and that every airfoil it drops
carries one of the two new flags (§5), so every older screen accepts and
rejects exactly the files it did in v1. Solver, fixed parameters, sweep
protocol, retry and the generating commit are therefore v1's, as above.

```
uv run scripts/audit_uiuc.py
uv run scripts/build_manifest.py --manifest configs/airfoils_m2_v2.txt \
    --parent configs/airfoils_m2.txt --tag m2_v2
uv run scripts/card_stats.py        # every number in §6-7 of this card
```
Derived 2026-09-24.

---

## 5. Exclusions

**Every criterion is geometric and applied a priori**, computable from the
`.dat` file before XFOIL runs. **Nothing is excluded on solver outcome** — no
airfoil was removed for hanging, failing to converge, or producing an odd
polar. Excluding on outcome would make the convergence rates in §6
meaningless.

1,665 files → **1,625 accepted, 40 excluded.** Screens overlap, so the
per-screen counts sum higher than the total:

| screen | count | what it catches |
|---|---|---|
| `multi_element` | 4 | slotted configurations (`30p-30n`, `cap21c`, `k2`, `raf6prop_sm`) |
| `not_normalized` | 9 | chord not [0,1] — 7 are *individual elements* of slotted configs distributed as separate files, each a valid closed contour so the multi-element screen cannot see them |
| `open_contour` | 3 | includes `naca1` = "NACA-1 COWL", a nacelle inlet lip: single surface, (1,1)→(0,0) |
| `too_thin` | 16 | t/c < 4% |
| `too_thick` | 12 | t/c > 30% |
| `no_thickness` | 1 | audit could not measure the section (`naca1`) |
| **`sparse_te`** *(new in v2)* | 3 | more than 15% of chord with no point between the last real point and the trailing edge |
| **`sparse_interior`** *(new in v2)* | 3 | more than 25% of chord with no point, inside the chord |

Each new screen fires on three of the 1,665 files; three of those six were
already excluded by older screens. The three new exclusions are `b707b` and
`b707c` (`sparse_te`) and `e49` (`sparse_interior`).

**On the thickness ceiling.** 30% is the only defense against a failure mode
where XFOIL reports convergence at every α while returning a CL curve that
rises, falls and rises again. Independent support: the thickest sections are
also the largest-trailing-edge-gap sections, so both measure the same thing —
geometry well outside what an integral boundary-layer method was built for.

**A retracted criterion.** A minimum point-count screen was proposed during
development and **withdrawn**: the sections it flagged were failing because of
sweep direction, not digitisation, and they converged at 100% once the sweep
was fixed. Recorded here because a withdrawn criterion is more informative
than an unmentioned one.

**Blunt trailing edge is *not* an exclusion criterion.** XFOIL handles finite
TE thickness. The corpus's TE-gap distribution is continuous with no natural
break (502/395/135/37/16 files above 0.001/0.002/0.005/0.01/0.02), so the
0.005 flag in the audit is descriptive only. No airfoil was excluded on it.

---

### 5.1 Point coverage — new in v2

**Why coverage matters.** XFOIL, and any fit of the geometry, sees only the
digitised points; between them the shape is whatever the curve through them
makes it. Where a file leaves a long stretch of chord empty, the section there
is undefined, and the polar describes the interpolant, not the airfoil.

**Why two screens, not one.** The CST class function x^0.5 · (1 − x) is zero
at the trailing edge, so the trailing-edge point is satisfied whatever the
shape weights are: **it carries no information about the shape.** A gap that
runs from the last real point to the trailing edge is therefore
*extrapolation*; a gap with points on both sides is *interpolation*. Planted on
five complete UIUC sections and refitted, the same gap does roughly ten times
more damage at the trailing edge (largest fit-to-true distance inside the gap,
fraction of chord):

| gap | 0.10 | 0.15 | 0.20 | 0.30 | 0.40 |
|---|---|---|---|---|---|
| interior | ≤ 0.004 | ≤ 0.003 | ≤ 0.003 | 0.004–0.015 | 0.017–0.068 |
| terminal | ≤ 0.005 | 0.003–0.010 | 0.008–0.019 | 0.036–0.137 | 0.16–1.08 |

`b707a` with a planted terminal gap of 0.40 grows a hump of 1.075 chords; the
real `b707b`'s fitted hump is 1.054.

**The three airfoils.**

| airfoil | points | gap | where |
|---|---|---|---|
| `b707b` | 31 | terminal 0.401 | nothing between 60% chord and the trailing edge, either surface |
| `b707c` | 33 | terminal 0.300 | nothing aft of 70% chord, either surface |
| `e49` | 24 | interior 0.338 | lower surface empty from 45% to 79% chord (and from 1% to 33%) |

For all three, what XFOIL analysed over those stretches is its own spline, not
the section. They converged on 327 of their 615 requested rows (53.2%,
against 88.6% for v1 as a whole).

**Where the thresholds come from.** Measured for every file by the audit
(`term_gap`, `int_gap`, `le_gap`, per surface and overall) and cut with the
distributions in view, over the 1,628 v1 airfoils:

- **Terminal:** 99th percentile 0.100 — the many files whose last point sits at
  90% chord, a gap the dose-response puts at the fit's own noise. The largest
  such is 0.101; then **nothing** until `b707c` 0.300 and `b707b` 0.401. The cut,
  0.15, sits mid-band where the terminal dose-response departs from noise.
- **Interior:** 99th percentile 0.111; a tail of six at 0.16–0.22 (`b737a`,
  `b737b`, `b737c`, `goe711`, `n8h12`, `du861372`) whose fits were overlaid on
  their files and are clean; then nothing until `e49` at 0.338. The cut, 0.25,
  sits past every file verified clean and before the interior dose-response
  departs.
- **Leading edge:** largest gap 0.026 (`clarkk`). The class function vanishes at
  the leading edge too, but every file is densely digitised there. Recorded;
  no screen.

**How it was found, and why no earlier check saw it.** A surrogate trained in
M3 predicted a drag coefficient of ~10¹¹ for `b707b`; the cause was traced to
the geometry. The criterion itself is geometric and blind to every outcome,
like the thickness ceiling before it. Three existing checks could not see it:

- the audit's `max_thickness` interpolates straight across a gap;
- the multi-element screen breaks a contour at 10× the file's *own* median
  point spacing, so a gap in a densely digitised file reads as a second element
  and is excluded, while a uniformly sparse file like `b707b` passes;
- the residual of M3's shape fit is measured only *at* the file's points.

**Not the retracted criterion.** The point-count screen withdrawn in v1 (above)
counted points. These screens measure where points are *missing*: `b707b`'s 31
points would pass any sensible count.

---

## 6. Population Statistics

Computed on v2 by `scripts/card_stats.py`, which reproduces every figure in
v1's §6 from v1's own files before computing these.

**Overall convergence: 88.7%** (295,326 of 333,125 rows).

| Re | mean per-sweep convergence | sweeps with <3 points | hangs | truncated peak (§7.2) |
|---|---|---|---|---|
| 1×10⁵ | 87.2% | 17 | 66 | 20.0% |
| 3×10⁵ | 85.4% | 36 | 137 | 38.2% |
| 1×10⁶ | 88.1% | 43 | 78 | 50.3% |
| 3×10⁶ | 91.7% | 38 | 40 | 75.8% |
| 1×10⁷ | 90.9% | 30 | 22 | 92.7% |

Convergence is **not** monotone in Re — the minimum is at 3×10⁵, not at either
extreme.

**Hangs: 343 of 8,125 sweeps (4.22%)**, all bounded by the 10 s timeout.
Strongly associated with **thinness**:

| t/c | sweeps | hangs | rate |
|---|---|---|---|
| ≤6% | 355 | 40 | 11.3% |
| 6–9% | 1,830 | 196 | 10.7% |
| 9–12% | 2,260 | 72 | 3.2% |
| 12–15% | 1,890 | 28 | 1.5% |
| 15–20% | 1,455 | 5 | 0.3% |

A 33× spread, monotone. 267 of 1,625 airfoils hang at least once. This is a
finding, not a filter — see §5.

**Retry: 8,035 of 14,912 attempts recovered (53.9%)**, 1.84 attempts per
sweep. Both figures are higher than at a single Reynolds number (41%, 1.5 —
v1 development figures, not recomputed), so the retry earns its place more
across the Re grid than it did at 1×10⁶ alone.

**Against v1:** every difference is the three removed airfoils (15 sweeps,
615 rows) — 327 converged rows, 3 hangs, 26 retry attempts.

---

## 7. Known Limitations

### 7.1 Every value is XFOIL's answer
Not a measurement. The dataset defines a *solver configuration*, not truth.
The panel study reached no plateau — CL continues to drift with panel count —
so 160 panels is a documented choice, not a converged value.

### 7.2 `cl_max` is often a truncation artifact
The α ceiling of 15° is the binding constraint at high Reynolds number, not
convergence. Stall moves to higher α as Re rises, so the fraction of sweeps
whose CL peak *is* the last converged point climbs from 20% at 1×10⁵ to
**92.7% at 1×10⁷**.

**Rule: `cl_max` is a stall value only when `a_clmax < a_max_conv`.**
The ceiling was not raised because extending to 20° costs ~24% more runtime,
pushes thick sections deeper into the fiction regime, and `cl_max` is a
*derived* quantity — a model that predicts CL(α) recovers it wherever the
curve is captured.

### 7.3 `slope_linear` is unreliable below ~3×10⁵
Median dCL/dα is 0.1206/deg at Re = 1×10⁵ against 0.110–0.112 at higher Re —
*above* the inviscid thin-airfoil value of 0.1097, which viscous effects
cannot produce. It is laminar separation bubble behaviour, where the bubble
shortens with incidence and acts as added camber; v1's analysis found it
survives dropping every fit with R² < 0.95 (not recomputed for v2). Median R²
falls to 0.984 at 1×10⁵ against 0.999 at 1×10⁶.

**Always read `slope_linear` together with `slope_r2`.** Ten sweeps have a
*negative* fitted slope, all at Re = 1×10⁵, all well converged — a bad
statistic on good data.

### 7.4 Low-Reynolds oscillation — **the most important limitation for modelling**
CL and CD oscillate with period 2 at the α grid spacing on many Re = 1×10⁵
polars. Quantified by `cl_zigzag` (0 for a straight line, 1.0 for a pure
sawtooth). Medians by Re: **0.210, 0.078, 0.052, 0.033, 0.020.**

High Reynolds number supplies an empirical null: the median at 1×10⁷ is
0.020, so the 1×10⁵ median is ten times it.

- **Not geometry.** 361 airfoils are smooth at 1×10⁷ (<0.05) and sawtoothing
  at 1×10⁵ (>0.3). 2 of 1,594 sawtooth at 1×10⁷.
- **Not the sweep protocol.** Re-running the six worst cases with a fresh
  XFOIL process at every α — no warm start at all — reduced the score by only
  ~20% (0.93–1.02 → 0.62–0.95), still 15–30× the high-Re null (v1 development
  experiment).
- **Therefore a property of XFOIL at low Re**, consistent with
  laminar-separation-bubble reattachment being hypersensitive to incidence and
  resolved onto discrete panel nodes.

**Why this matters:** the oscillation is *deterministic*. A flexible model
will fit it, and a validation split drawn from the same sweeps will not reveal
the error. Filter or down-weight on `cl_zigzag`.

### 7.5 Convergence labels are path-dependent
Whether a given α converges depends on the sweep that reached it. The outward
march plus `INIT` mitigates this; it does not remove it. A point recovered by
cold retry is *labelled* converged, and that label is a property of the
protocol as much as of the flow.

### 7.6 `*_trans_idx` are solver artifacts
`top_trans_idx` / `bot_trans_idx` are panel indices, bounded by the 160-panel
grid. They are near-redundant with the physical `top_xtr` / `bot_xtr`. Keep
them for QC; **do not use them as model targets** — they encode the panel
count.

### 7.7 Retry blind spot
The cold retry walks contiguous failure runs and stops at the first attempt
that fails. For a long failure block it therefore never reaches the far end,
even where those points would have recovered.

### 7.8 No bimodality in any quality metric
Three metrics — TE gap, `valley_depth`, `cl_zigzag` — all give continuous
distributions with no natural break. **Any threshold on them is a choice, not
a discovery.** The QC file therefore records numbers and leaves thresholds to
the consumer. In particular the `valley_depth > 0.05` cut used during
development flags 31.6% of sweeps at Re = 1×10⁵ and 0.5% at 1×10⁷; it is not a
fiction detector at population scale.

---
*The `valley_depth` percentages above are v1's, not recomputed; removing three
of 1,628 airfoils can move them by at most 0.2 percentage points.*

### 7.9 Point coverage below the thresholds
The screens (§5.1) remove gaps longer than 0.15 chord at the trailing edge and
0.25 inside the chord. Shorter gaps remain, and are common: most older files
place their last point at 90% chord. The dose-response puts such gaps at the
noise of a shape fit — but it was measured on a CST fit, **not on XFOIL's
spline**, which is a different interpolant. For the labels, the thresholds are
therefore a judgement informed by the fit, not a measurement of XFOIL.

### 7.10 Figures in v1's card that do not reproduce
v1's §7.3–7.4 figures — the `cl_zigzag` medians (0.253, 0.105, 0.065, 0.045,
0.030), the 1×10⁵ slope and R² medians (0.1250, 0.963) and the 357 / 1-of-1,554
counts — do **not** reproduce from v1's own QC file under any sweep filter
tried (`n_converged` ≥ 1, 3, 5, 10, 20; `slope_n_fit` ≥ 5, 10). They most
likely come from an earlier QC run during development. Every *qualitative*
claim they supported holds on the committed files; the values in this card are
recomputed. v1's §6 reproduces exactly, and so does §8's oscillation threshold
(0.148 is the 99th percentile of `cl_zigzag` at 1×10⁷).

---

## 8. Recommended Use

**Split by airfoil, never by row.** Forty-one α of the same section straddling
a random split produces a high and meaningless R². Hold out whole airfoils.

**Filter on reliability, not on outcome.** Suggested per-sweep flags derived
from the QC file — all thresholds the consumer's to choose:

| flag | suggestion |
|---|---|
| sparse | `n_converged < 10` |
| truncated peak | `a_clmax == a_max_conv` → `cl_max` unusable |
| slope unreliable | `slope_r2 < 0.95` |
| oscillating | `cl_zigzag` above the high-Re 99th percentile (0.148, at 1×10⁷ — unchanged from v1; `card_stats.py`) |
| interrupted | `timed_out` → rows above the hang are *unattempted* |

**Use the failures.** `converged` is a label, not missing data. A model that
predicts where XFOIL fails is more useful than one trained only on successes.

---

---

## 9. Maintenance

| | |
|---|---|
| **Owner** | Alejandro Lopez Ortega |
| **Update cadence** | v2 is frozen. Any change to the solver configuration, manifest, or Reynolds grid produces a new version with its own card rather than an update in place, since results are only comparable within a version. |
| **Relationship to v1** | v2 supersedes v1 for modelling from M3 on. v1 remains the record of what M2 produced and of every result computed on it. |
| **Versioning** | manifest `configs/airfoils_m2_v2.txt`; data derived from v1 by the commands in §4.1 |
| **Statistics** | every number in §6–7 regenerable with `scripts/card_stats.py` |
| **Known open questions** | Where v1's §7.3–7.4 figures came from (§7.10). Cold start converged *better* than marching on 2 of 6 severe-oscillation cases (18→26, 27→32 of 41); a Reynolds-dependent sweep protocol is untested. `goe802b`'s file has a sharp local bump on its lower surface near 10% chord — a feature of the drawing or a digitisation error; not decidable from the file. |
| **Feedback** | Not currently accepting feedback; this is a personal research dataset |

---

## 10. Glossary

**α (alpha)** — angle of attack, degrees.
**CL, CD, CDp, CM** — lift, total drag, pressure drag, pitching moment coefficients.
**Ncrit** — amplification factor at transition in XFOIL's e^N model; 9 ≈ average wind tunnel.
**Laminar separation bubble** — a region where the laminar boundary layer separates, transitions, and reattaches. Dominant at low Reynolds number and the source of §7.3 and §7.4.
**Panel** — a discrete element of the airfoil surface; 160 here.
**Polar** — the set of coefficients over a range of α at fixed Re.
**`e^N` method** — XFOIL's transition prediction model.
**Selig format** — airfoil coordinates ordered from the trailing edge, over the upper surface to the leading edge, back along the lower surface.
**Class function** — the factor x^N1 · (1 − x)^N2 in a CST (Kulfan) shape; with N1 = 0.5, N2 = 1 it is zero at both the leading and the trailing edge.
**Terminal gap** — the chord-wise distance from the last point before the trailing edge to the trailing edge, per surface (`term_gap`).
**Interior gap** — the largest chord-wise distance between consecutive points away from either edge (`int_gap`).
