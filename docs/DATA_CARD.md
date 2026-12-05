# Data Card — UIUC/XFOIL Airfoil Polar Dataset v1

> **Erratum, 2026-09-24** (the data is unchanged). `b707b`, `b707c` and `e49` have
> coordinate files with long stretches of chord and no points; their polars describe
> XFOIL's spline across the gap, not the sections. The §7.3–7.4 figures do not
> reproduce from this dataset's own QC file (§6 and §8's 0.148 do). Both points are
> resolved in `DATA_CARD_v2.md`, which supersedes this card for modelling.
---

## 1. Dataset Summary

|                      |                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Name**             | UIUC/XFOIL Airfoil Polar Dataset v1                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| **Version**          | 1.0, tag `m2`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| **Published**        | 2026-09-13                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| **Rows**             | 333,740                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| **Grain**            | one row per (airfoil, Reynolds number, angle of attack)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| **Airfoils**         | 1,628 (from 1,665 UIUC files; 37 excluded, §5)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| **Reynolds numbers** | 1×10⁵, 3×10⁵, 1×10⁶, 3×10⁶, 1×10⁷                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| **Angle of attack**  | −5° to +15°, step 0.5° (41 values)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| **Size**             | 40 MB (rows) + 2.6 MB (meta) + 1.8 MB (qc)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| **Format**           | CSV                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| **License** | The generated dataset (XFOIL polars, CST fits) is released under CC BY 4.0. It covers what this project computed and grants no rights in the source geometry. Two upstream components have their own terms:<br><br>- **Source geometry** comes from the UIUC Airfoil Coordinates Database (M. Selig, UIUC Applied Aerodynamics Group). The coordinate files are not under any license. They are redistributed in `data/raw/uiuc/` with Prof. Selig's permission (December 2026) so that this dataset can be reproduced; for any other use, obtain them from the database. See `NOTICE`. No LSAT wind-tunnel data was used — this dataset is entirely computational.<br>- **XFOIL 6.99** (M. Drela and H. Youngren, Massachusetts Institute of Technology) is distributed under the GNU GPL. The GPL governs XFOIL's source and binaries; it does not extend to data produced by running it. XFOIL was used as an unmodified tool and is not redistributed here, so no GPL obligation attaches to this dataset. Reproducing it requires building XFOIL separately (§4). <br><br>*This row corrected 4 Dec 2026, after the UIUC reply; the rest of this card is as produced in M2.* |
| **Repository**       | https://github.com/alejandro-lopez-ortega/airfoil-surrogate                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| **Contact**          | Alejandro Lopez Ortega alopezor@protonmail.com                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| **Citation**         | @dataset{runm2_v1,<br>  author  = {Alejandro Lopez Ortega},<br>  title   = {UIUC/XFOIL Airfoil Polar Dataset v1},<br>  year    = {2026},<br>  version = {1.0},<br>  url     = {(https://github.com/alejandro-lopez-ortega/airfoil-surrogate)},<br>  note    = {Geometry from the UIUC Airfoil Coordinate Database;<br>             coefficients computed with XFOIL 6.99}<br>}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |

**One-paragraph description.** Viscous two-dimensional aerodynamic
coefficients for 1,628 airfoil sections from the UIUC Airfoil Coordinate
Database, computed with XFOIL 6.99 across five Reynolds numbers and 41 angles
of attack. Each row carries lift, drag, pressure drag and moment coefficients,
transition locations, and an explicit convergence flag. Companion files record
per-sweep provenance and per-sweep quality statistics. The dataset is intended
as training data for a fast surrogate model of XFOIL, not as a source of
experimental truth.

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

## 3. Files and Schema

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

---

## 5. Exclusions

**Every criterion is geometric and applied a priori**, computable from the
`.dat` file before XFOIL runs. **Nothing is excluded on solver outcome** — no
airfoil was removed for hanging, failing to converge, or producing an odd
polar. Excluding on outcome would make the convergence rates in §6
meaningless.

1,665 files → **1,628 accepted, 37 excluded.** Screens overlap, so the
per-screen counts sum higher than the total:

| screen | count | what it catches |
|---|---|---|
| `multi_element` | 4 | slotted configurations (`30p-30n`, `cap21c`, `k2`, `raf6prop_sm`) |
| `not_normalized` | 9 | chord not [0,1] — 7 are *individual elements* of slotted configs distributed as separate files, each a valid closed contour so the multi-element screen cannot see them |
| `open_contour` | 3 | includes `naca1` = "NACA-1 COWL", a nacelle inlet lip: single surface, (1,1)→(0,0) |
| `too_thin` | 16 | t/c < 4% |
| `too_thick` | 12 | t/c > 30% |
| `no_thickness` | 1 | audit could not measure the section (`naca1`) |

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

## 6. Population Statistics

**Overall convergence: 88.6%** (295,653 of 333,740 rows).

| Re | mean per-sweep convergence | sweeps with <3 points | hangs | truncated peak (§7.2) |
|---|---|---|---|---|
| 1×10⁵ | 87.2% | 17 | 67 | 20.0% |
| 3×10⁵ | 85.4% | 36 | 137 | 38.3% |
| 1×10⁶ | 88.1% | 43 | 78 | 50.3% |
| 3×10⁶ | 91.6% | 39 | 41 | 75.8% |
| 1×10⁷ | 90.8% | 31 | 23 | 92.7% |

Convergence is **not** monotone in Re — the minimum is at 3×10⁵, not at either
extreme.

**Hangs: 346 of 8,140 sweeps (4.25%)**, all bounded by the 10 s timeout.
Strongly associated with **thinness**:

| t/c | sweeps | hangs | rate |
|---|---|---|---|
| ≤6% | 355 | 40 | 11.3% |
| 6–9% | 1,835 | 198 | 10.8% |
| 9–12% | 2,265 | 72 | 3.2% |
| 12–15% | 1,895 | 29 | 1.5% |
| 15–20% | 1,455 | 5 | 0.3% |

A 33× spread, monotone. 269 of 1,628 airfoils hang at least once. This is a
finding, not a filter — see §5.

**Retry: 8,039 of 14,938 attempts recovered (53.8%)**, 1.84 attempts per
sweep. Both figures are higher than at a single Reynolds number (41%, 1.5),
so the retry earns its place more across the Re grid than it did at 1×10⁶
alone.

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
Median dCL/dα is 0.1250/deg at Re = 1×10⁵ against 0.107–0.111 at higher Re —
*above* the inviscid thin-airfoil value of 0.1097, which viscous effects
cannot produce. This survives dropping every fit with R² < 0.95, so it is not
a fitting artifact: it is laminar separation bubble behaviour, where the bubble
shortens with incidence and acts as added camber. Median R² falls to 0.963 at
1×10⁵ against 0.999 at 1×10⁶.

**Always read `slope_linear` together with `slope_r2`.** Ten sweeps have a
*negative* fitted slope, all at Re = 1×10⁵, all well converged — a bad
statistic on good data.

### 7.4 Low-Reynolds oscillation — **the most important limitation for modelling**
CL and CD oscillate with period 2 at the α grid spacing on many Re = 1×10⁵
polars. Quantified by `cl_zigzag` (0 for a straight line, 1.0 for a pure
sawtooth). Medians by Re: **0.253, 0.105, 0.065, 0.045, 0.030.**

High Reynolds number supplies an empirical null: undisputed polars score
0.02–0.05, so a 1×10⁵ sweep at 0.47 is 10–20× a clean measurement.

- **Not geometry.** 357 airfoils are smooth at 1×10⁷ (<0.05) and sawtoothing
  at 1×10⁵ (>0.3). Exactly 1 of 1,554 sawtooths at 1×10⁷.
- **Not the sweep protocol.** Re-running the six worst cases with a fresh
  XFOIL process at every α — no warm start at all — reduced the score by only
  ~20% (0.93–1.02 → 0.62–0.95), still 15–30× the high-Re null.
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
| oscillating | `cl_zigzag` above the high-Re 99th percentile (0.148) |
| interrupted | `timed_out` → rows above the hang are *unattempted* |

**Use the failures.** `converged` is a label, not missing data. A model that
predicts where XFOIL fails is more useful than one trained only on successes.

---

## 9. Maintenance

|                          |                                                                                                                                                                                                                         |
| ------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Owner**                | Alejandro Lopez Ortega                                                                                                                                                                                                  |
| **Update cadence**       | v1 is frozen. Any change to the solver configuration,  <br>manifest, or Reynolds grid produces a new version with its own card rather  <br>than an update in place, since results are only comparable within a version. |
| **Versioning**           | git tag `m2`; data regenerable from the manifest and commands in §4                                                                                                                                                     |
| **Known open questions** | Cold start converged *better* than marching on 2 of 6 severe-oscillation cases (18→26, 27→32 of 41). A Reynolds-dependent sweep protocol is untested.                                                                   |
| **Feedback**             | Not currently accepting feedback;  <br>this is a personal research dataset                                                                                                                                              |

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


