## 2026-08-11 — Session A

- WSL installed; auto-launch didn't fire, needed `wsl --install -d Ubuntu` manually
- UNIX user `alopezor` created
- `nvidia-smi` from Ubuntu sees 5090, driver 591.86 / CUDA 13.1 max
- **NEXT:** Session B — apt update/upgrade, build tools, `uv` install

## 2026-08-11 — Session B

- Updated Ubuntu package index and upgrade
- Installed build tooling: `gfortran`
- Confirmed python
- Configured git identity
- Installed `uv`
- **NEXT:** Session C: XFOIL installation

## 2026-08-13 — Session C — COMPLETE. M0 XFOIL requirement met.

- Built xfoil 6.99 from `christophe-david/XFOIL_compilation`, ~40 min, no edits needed — DOUBLE PRECISION (`-fdefault-real-8`) + `-std=legacy`. `libPlt_gDP.a`. Confirms the apt SIGFPE was single-precision numerical breakdown, not a code bug
- **ACCEPTANCE PASSED:** CL 0.5580 @ a=5 (identical to apt), ASEQ 0 6 2 all four alphas, exit 0
- Build log noise = warnings only (F77 rank mismatch, arithmetic IF). Read build logs bottom-up; check the artifact exists, not the scary strings
- `GFORTRAN_UNBUFFERED_ALL=y` still goes in the driver env — cheap insurance
- Binary on PATH via `.bashrc`; apt xfoil removed
- **NEXT (Sat):** Session D — PyTorch/CUDA check, NeuralFoil, repo skeleton

## 2026-08-14 — Session D

- Created project with uv
- Built project structure and edited gitignore
- Installed pytorch
- Passed D5 gate ~110 Tflop/s
- Installed neuralfoil
- D7 PASS. NF xlarge vs my XFOIL, NACA0012 a=5 Re=1e6: CL 0.17%, CD 0.31% (matches their published ~0.38%), Top_Xtr 6.2%
- Cm: use ABSOLUTE error only. Symmetric sections -> Cm ~ 0 -> % error meaningless.
- FIX in plan success criteria S1.
- NF predicts ~198 outputs: theta/H/ue_vinf at 32 stations x 2 surfaces = XFOIL's integral BL state variables. Cp = 1-(ue/vinf)^2 comes free.
- DESIGN QUESTION for M3: predict BL state or predict coefficients?
- Initialized github repository

## 2026-08-17

- Downloaded UIUC airfoil database
- 1665 profiles
- NACA0012 is called N0012
- `30p-30n.dat` cannot be examined by x-foil (3 component foil with slats and flaps deployed)
- File format is ASCII text, with CRLF line terminators
- `s9104` and `s9104BTE` files have comments

## 2026-08-18 — Session F — COMPLETE. UIUC audit, 1665 files.

- 4 multi-element (`30p-30n`, `cap21c`, `k2`, `raf6prop_sm`) — detected by point-to-point jump, NOT by TE crossings: high-lift files normalize to stowed chord so only the main element reaches x=1.
- 98 files (6%) with names starting T/F — XFOIL name-detection risk, driver must sanitize unconditionally. Whole Wortmann FX family affected.
- 1 open contour: `naca1.dat` = NACA 1-series COWL, single meridional line, not an airfoil. Exclude.
- ~130 blunt TE at te_dy>0.005 with te_dx<=0.05. Rotor/prop/LS(1)/turbine roots. Threshold is an M3 resampler decision, revisit then. `te_dx`/`te_dy` kept as raw cols.
- Thickness routine validated: `fx79w660a`->0.664, `ah93w480b`->0.478, `fx79w470a`->0.464 match the thickness encoded in their designations.
- **NEXT (Wed):** Session G, XFOIL by hand. LOAD/PANE/PACC on `clarky.dat`, then the NACA 0012 reference gate (CL 0.5580 @ a=5).

## 2026-08-19 — Session G (run xfoil by hand)

- Run xfoil from file (using pane after file name) and from internal NACA0012 profile and produced polar plot of aerodynamic properties vs angle of attack
- Summarized the keystroke sequence in python file: `xfoil_keystrokes.py`

## 2026-08-19 — Session H

- Wrote XFOIL python runner with two run functions: `run_polar_naca` and `run_polar_from_dat`. They handle the geometry load distinction: library profiles are already normalized in number of panels, data profiles are not. The `from_dat` adds `\nPANE` which is the CLI command line for remeshing (repaneling) so all profiles use the same discretization. Each runner then calls `run_polar`, which executes XFOIL and parses the output polar into a dictionary called `rows` with key the angle of attack and properties "CL, CD, etc"

## 2026-08-21 — Session I — COMPLETE

Driver hardening / deliberate failure injection.

Wrote `scripts/stress_xfoil.py`: I1-I5 as functions returning pass/fail, so they convert to `tests/test_xfoil.py` at M4 by swapping prints for asserts.

- **I1** garbage .dat — PASS 0/7 converged, no exception, no hang, exits cleanly.
- **I2** past stall (0-25) — PASS 24/26 converged. See finding below.
- **I3** T/F name bug — NEGATIVE RESULT — see below.
- **I4** hang + orphan — Initially FAILED: `proc.communicate()` closes stdin, XFOIL reads EOF and exits, so no hang was ever created. Fixed by `proc.wait(timeout=5)` leaving the pipe open, and `proc.wait()` (not `communicate`) to reap after `killpg`. Then PASS, `pgrep -x xfoil` empty.
- **I5** temp dir leak — PASS 0 leaked (set difference on `/tmp/tmp*`, not a count).

**FINDING 1 — T/F name bug is NOT live on this build.** `fx76120.dat` with and without name sanitization gives identical CL to 4 decimals across a=0..6. So our gfortran 13 double-precision build reads the name correctly, contra the UIUC warning. Sanitizing stays in (costs nothing, protects anyone rebuilding on another compiler) but it is insurance, not a load-bearing fix. Affects 98 files if it ever becomes live.

**FINDING 2 — XFOIL returns non-physical CONVERGED solutions in deep stall.** NACA 0012 @ Re=1e6: clean curve, 0.107/deg linear slope through a=8, CLmax 1.388 at a=16 (matches published 1.3-1.4 at 15-16deg), post-stall decay to a=20. a=21,22 fail to converge. a=23,24,25 "converge" at CL ~0.61, flat with alpha. That flatness is the tell — the integral BL formulation has no validity in massively separated flow and has found a self-consistent state that is not the flow. This matters more than honest failures: a missing row is labelled, a converged-but-wrong row becomes training data. ACTION for M2 data card: decide alpha ceiling. Options are (a) cap at 15-18 and don't model stall, (b) generate wide and flag post-CLmax as low-confidence, (c) keep all and be explicit the surrogate models XFOIL, not reality. M1's -5..15 range is unaffected.

**FINDING 3 — FX 76-120 is a SYMMETRIC section**, 12% thick, max t at 27.6% chord. Audit gives max_camber 0.0, le_y 0.0, LE at index 48 of 97. CL(0)=0.0000 in I3 is correct, not a corrupted geometry. (Claude predicted camber; wrong.)

### OPEN ITEMS

- `te_gap` writes NaN on files with valid coordinates (`fx76120`: 97 points, NaN gap). `is_open_contour` and `is_blunt_te` are both correct, so the underlying checks work and only the reported number is missing. Likely fallout from the `te_dx`/`te_dy` refactor. Low priority — grep `te_gap` in `scripts/audit_uiuc.py`.
- I4 duplicates `run_polar`'s kill logic rather than exercising it. Honest fix is a debug flag on `run_polar` that skips sending stdin. ~5 min, do at M2.
- Read `src/airfoil_surrogate/xfoil.py` properly. Claude wrote the plumbing and the prepare-callback restructure; the parser and keystroke template are mine. Needs to be fully understood before M2 adds parallelism to it.

**M1 GATE STATUS:** definition of done is "handles convergence failure and process hangs without human intervention" — that is now demonstrated.

Remaining: Session J (20 airfoils -> CSV, physics check, NeuralFoil cross-check, tag m1). Due Aug 30, on track for tomorrow. **NEXT (Sat):** Session J. Pick 20 from the audit (exclude `naca1`, `30p-30n` and its three element files, the 4 multi-element). Preflight first.

## 2026-08-21 — Session J — COMPLETE

**M1 DELIVERED** (due Aug 30, 8 days early).

- `scripts/run_m1.py` -> `data/processed/m1_polars.csv`
- 20 airfoils x Re=1e6 x alpha -5..15 step 0.5 = 820 rows EXACTLY.
- No timeouts. All exit codes 0. Preflight passed (NACA 0012 CL=0.5580 @ a=5).
- Overall convergence 536/820 = 65.4% (deliberately low: 5 of the 20 were chosen as edge cases).

### PHYSICS VALIDATION (J3 gate)

- Lift-curve slopes 0.104-0.115 /deg vs thin-airfoil theory 0.110. — **PASS**
- `n0012` / `naca0008` / `naca0021`: CL0 = 0.0000 and CM0 = 0.0000 exactly. — **PASS**
- `clarky` reproduces Wednesday's hand-run polar. — **PASS**
- `e423` CL0=1.09, CM0=-0.23 — correct for a high-lift Eppler. — **PASS**
- CD floors 0.004-0.010 across the well-behaved sections. — **PASS**
- `ht22` CM0 = -0.0069 vs -0.08..-0.27 for conventional cambered sections. Reflex confirmed by MEASUREMENT, not by filename. Selection was right.

### WHICH AIRFOILS FAIL, AND WHY: FOUR DISTINCT MODES

1. **COARSE DIGITIZATION OF THIN SECTIONS -> 0% convergence** `b737c` (45 pts, 10.0% thick), `b737d` (45 pts, 10.8%), `m7` (31 pts, 6.2%). `b737a` (45 pts, 15.4%) converges 39/41 — same file quality, thicker, works. So it is point count AND thinness together, not either alone. A supercritical section needs resolution at the LE suction peak and in the aft camber; 22 points per surface cannot describe it. PANE re-panels to ~160 but can only interpolate what was digitized — it cannot recover curvature that was never there. **M2 LEVER:** minimum point count ~50-60.
    
2. **EXTREME THINNESS, WELL DIGITIZED -> 0% convergence** `sc20402`: 205 points, so NOT a digitization problem. 2.0% thick, 0.5% camber. XFOIL's integral BL formulation degrades when BL thickness approaches body thickness. x_max_camber = 1.0 (aft loading, supercritical signature). **M2 LEVER:** thickness floor ~4%.
    
3. **EXTREME THICKNESS -> two OPPOSITE failures, same family** `fx79w470a` (47%): 0/41 converged and burned 34 s doing it — 30x the runtime of any other case. Expensive failure. `fx79w660a` (66%): 41/41 "converged" and every value is FICTION. CL rises to 0.236 @ 2.5deg, FALLS to 0.228 @ 5 and 0.212 @ 7.5, then climbs to 0.79 @ 15. Lift decreasing with incidence and recovering is not a thing airfoils do. CD 0.05-0.13, ~10x normal. 41 self-consistent solutions describing no flow. THE SECOND IS THE DANGEROUS ONE. A missing row is labelled; a converged-but-wrong row becomes training data. **M2 LEVER:** thickness ceiling ~30%, and per-case timeout well below default (34 s x 8,325 cases is a lot of wall clock spent on cases that fail anyway).
    
4. **WARM-START PATH DEPENDENCE -> isolated spurious dropouts** `n0012` fails at EXACTLY -2.0 and +2.0 while +/-1.5 and +/-2.5 converge. `e423` at 5.0, 8.5, 13.0. `b737a` at -1.0 and 7.0. Isolated single-alpha holes in the middle of the linear range. PROVED: cold-start, one alpha alone -> a=2.0 converges, CL=0.2142, identical to Wednesday's upward sweep. a=-2.0 gives -0.2142, perfectly antisymmetric. CONCLUSION: `converged` is NOT a property of (airfoil, alpha, Re). It is a property of the PATH TAKEN TO REACH IT. ASEQ marching from -5 carries a BL state that poisons specific points. ~2% of M1 rows are mislabelled for reasons with nothing to do with aerodynamics. This is the strongest argument for the design decision not yet implemented: sweep OUTWARD FROM ZERO with INIT between directions, so no point inherits a state from 20 deg away. Plus a cold-start retry for any alpha that fails — cheap, since failures are a small fraction, and it converts most spurious failures into real data. WHY IT MATTERS AT M2: NeuralFoil-style confidence heads train on this exact flag. Teaching a model that XFOIL fails at a=2 on a NACA 0012 is teaching it noise.
    

### CONTRAST WORTH KEEPING

- Isolated single-alpha failures = artifact (mode 4).
- Contiguous BLOCKS of failures = real (`sc21006` fails 3.0-15.0 continuously, `rc0864c` fails everywhere but 4 points).

That distinction is a usable heuristic for auditing M2 output at scale.

### CARRIED TO M2 DATA CARD

- Exclusion criteria now have evidence: min point count, thickness floor/ceiling, multi-element, open contour.
- Alpha ceiling still undecided (deep-stall false convergence, Session I finding).
- Sweep direction / INIT / cold-start retry to be implemented.
- Document that convergence labels are path-dependent unless the sweep is fixed.

**M1 GATE:** all criteria met. Tagged m1.

## 2026-08-21 — Session K

Sweep partition, cold-start retry, panel-count decision. Three findings, one of which retracts a conclusion from Session J.

### Headline

|run|converged|note|
|---|---|---|
|Session J (single ASEQ, -5 -> +15)|536/820 = **65.4%**|baseline|
|Session K (outward from 0, + retry)|624/820 = **76.1%**||
|... excluding the 4 still-dead airfoils|614/656 = **93.6%**||

Attribution: **partition +80 rows, retry +8.** The outward march is doing almost all the work. The retry is worth keeping, but as a label correction, not as a convergence lever.

### RETRACTION: failure mode 1 was wrong

Session J recorded three B737 sections failing at 0%, 0%, and 95% and attributed it to coarse digitisation of thin supercritical shapes (~45 pts). That produced a proposed minimum-point-count exclusion of 50-60 for M2. Marched outward from zero, `b737c` goes 0% -> 100% and `b737d` 0% -> 97.6%.

The physics is clean:

||slope (per deg)|CL(0)|CD_min|
|---|---|---|---|
|b737a|0.1116|+0.1367|0.00957|
|b737c|0.1105|+0.1408|0.00562|
|b737d|0.1099|+0.1512|0.00523|

Thin-airfoil theory gives 0.110/deg. Positive CL(0) for cambered sections. Nothing wrong with these airfoils at all. They were being destroyed by the sweep direction. Marching in from -5 deg poisons the boundary layer state before the solver ever reaches the linear range.

**Consequence: the minimum-point-count exclusion has no evidence behind it any more.** `m7` (31 pts) is still 0%, but that is now n=1, not a family of three. Do NOT put a point-count filter in M2 on this basis — it would have excluded hundreds of UIUC files for a defect that was ours, not theirs.

The thickness floor still stands: `sc20402` (2% thick) went 0% -> 7.3%, and the three points that converged are all at or below 0 deg lift.

### Retry cascade: works, small, and does not distinguish truth

8 recoveries out of 820. Confirmed working end-to-end:

- `n0012` @ +2.0 recovered cold, CL = 0.2142, matching the hand-run value
- `sc21006` recovered a contiguous 1.0-2.5 block, 4 points
- `e423` @ 5.0 recovered
- `n0012` @ -2.0 is the one remaining failure in that airfoil, and it does not recover. Run by hand: it genuinely does not converge cold either. So it is NOT a bug in the down-direction retry, and NOT a warm-start artifact — it is the same class as `e423` @ 8.5. Failure mode 5 confirmed on a second airfoil, and notably on a symmetric section where +2.0 converges and -2.0 does not. The solve is not symmetric even where the geometry is.

**Caution for the data card:** one of the 8 recoveries was `fx79w660a` @ -3.5. That airfoil is still 100% "converged" and still producing fiction — CL rises to 0.298 at 4.0 deg, falls to 0.273 and 0.228, then recovers. The retry recovers LABELS, not TRUTH. Mode 3 is untouched by anything in this session, and the thickness ceiling is still the only defense against it.

### Panel count: N = 160, decided

Ran the full M1 set at N = 160 / 200 / 260 / 320, retry off.

The finding that decided it: hangs

|N|hangs|which|
|---|---|---|
|160|**0/20**|—|
|200|3/20|sc20402, m7, b737c|
|260|3/20|m7, rc0864c, e836|
|320|3/20|goe531, rc0864c, b737c|

All pinned at exactly 120.1s (the timeout). `e836` @ N=260 hung mid-sweep with 15 points already written, so this is a non-terminating solve, not a stuck prompt. Unpredictable from geometry: `b737c` hangs at 200 and 320 but runs in 3.1s at 260.

N=160 was run through the same PPAR block, so the paneling commands are controlled for. The difference is N alone.

At 15% incidence over M2's ~1,650 jobs, higher N would mean hundreds of 120-second stalls. That alone settles it.

### Value convergence: real but negligible

Median |deviation| from N=320, over 447 points on 13 airfoils that converged at all four N and never hung:

|N|CL|CD|CM|
|---|---|---|---|
|160|0.261%|0.726%|1.370%|
|200|0.178%|0.457%|0.804%|
|260|0.071%|0.215%|0.289%|

Monotone, roughly halving per step, **no plateau**. Panel independence is not reachable within a sane budget.

In absolute terms: median CL spread across all four N is **0.0017**, which is 0.07% of the dataset's CL range (~2.59).

### Why not converging is acceptable

The dataset defines a SOLVER CONFIGURATION, not truth. A fixed N gives a fixed bias that the model learns consistently. Panel independence would only matter when comparing against experiment. Any surrogate's own error will be an order of magnitude above 0.07%.

Session J's 0.6% observation on `e423` was real, but it was measured near separation on a high-lift section — the worst case, not the typical one.

### Cost, for the record

Median runtime per airfoil, hangs excluded: 0.84s / 1.42s / 2.12s / 2.67s = 1.00x / 1.69x / 2.53x / 3.18x.

### Decision

- **N = 160 for the entire M2 dataset.** Zero hangs, cheapest, truncation well below model error, M1 remains comparable, and preflight's 0.5580 reference stays valid — it is the N=160 value exactly.
- Do not vary N within a dataset and never use it as a retry lever: a point recovered at a different N carries a systematic offset correlated with difficulty, present exactly at the hard points and absent everywhere else.

### Where failures now live

196 remaining, of which ~164 are the four dead airfoils (`m7`, `fx79w470a`, `sc20402`, `rc0864c`). Above that floor of ~4 per alpha, the residual concentrates at alpha = 14.5 (9) and 15.0 (8). That is stall, not artifact — which is what the alpha ceiling question is for.

Down sweep 40 failures, up sweep 156. Asymmetry expected: the up sweep is 31 alphas to the down sweep's 10, and stall lives at the top.

### Carried into M2

1. **N = 160**, fixed, documented. DECIDED.
2. **Minimum point count** — WITHDRAWN, no evidence.
3. **Thickness floor 4%** — stands (`sc20402`).
4. **Thickness ceiling ~30%** — stands, and is the ONLY defense against mode 3 (`fx79w660a`). Retry does not help here.
5. **Alpha ceiling** — still open. Residual failures cluster at 14.5-15.0.
6. **Per-case timeout** — now demonstrably load-bearing, not just insurance. 20s caught six hangs across the panel study. Keep it well below the default; consider 30s at N=160 given median 0.84s.
7. **Parallelism** — still unexercised. Session L.

### Schema changes this session

- Added: `sweep` (per-row, not per-run), `converged_via` (march / cold_retry / null), `n_panels`.
- Renamed: `top_itr`/`bot_itr` -> `top_trans_idx`/`bot_trans_idx`. They track panel count exactly (160.0 at N=160, 200.0 at N=200) and pair with Xtr = 1.0. They are transition node indices, not iteration counts.
- Removed: `a_step` from meta — meaningful only for a uniform grid, and a stale value would look authoritative.

### XFOIL quirks added to the list

- `ASEQ` with a zero delta produces **no points and no error**. Single alphas must use `ALFA`.
- `PACC` keeps accumulating across `INIT`. Verified by hand.
- `PPAR` changes the parameter; `PANE` applies it. Two blank lines back out of the sub-menu.
- XFOIL can enter a non-terminating solve at higher panel counts. Not a prompt hang — it writes points first, then stops.

## 2026-08-21 — Session L

Parallelism de-risk. Ran a day early, on the back of Session K. This was the last unexercised piece of Phase 0.

### Result

100 UIUC airfoils x 1 Re x 41 alphas = 4,100 rows, at N=160, retry on.

|workers|wall|throughput|
|---|---|---|
|1|183.4s|0.55 job/s|
|20|33.3s|3.00 job/s|

5.5x speedup. 4,100/4,100 rows. Zero exceptions.

### Equivalence: PROVEN

`diff <(cut -d, -f1-8 parallel.csv) <(cut -d, -f1-8 serial.csv)` -> empty.

Columns 1-8 (airfoil, re, mach, alpha, sweep, converged, converged_via, n_panels) are byte-identical across all 4,100 rows. Same row order, same convergence labels, same retry attribution at 1 worker and at 20.

max |diff| = **0.0** for cl, cd, cdp, cm, top_xtr, bot_xtr.

The full-file diff DOES light up every row, because `runtime_s` is per-job wall clock and can never match. That is expected. For future comparisons use `cut -d, -f1-18` to drop it — do not drop the column from the file, the timing data is wanted.

Determinism is not accidental. `as_completed` yields in FINISH order, so results are keyed by (airfoil, re) into a dict and the CSV is assembled by walking the ORIGINAL `jobs` list. The dict is used for random access only, never iterated. Change that and the byte-identical property goes away, along with the ability to run this check at all.

### Resource hygiene: CLEAN

- `pgrep xfoil` -> empty. No orphans, no zombies.
- `/tmp` -> 16 entries, none matching `tmp????????`

20 workers each created and destroyed a temp dir with an `af.dat` and polar files, and left nothing. Design decision 5 holds under concurrency.

Baseline for future runs: 16 entries, zero `tmp????????`. The second clause is the check; the count will drift with editor sessions.

### Threads, not processes

`ThreadPoolExecutor`, not `ProcessPoolExecutor`. The GIL is irrelevant here because almost no Python bytecode executes: each task builds a keystroke string, calls `Popen`, and blocks in `communicate()`, which RELEASES the GIL while waiting. Twenty threads sitting in `communicate()` hold zero GIL between them; twenty XFOIL processes run genuinely parallel under the Linux scheduler. Duty cycle of contended Python is roughly 0.1%.

Threads then avoid pickling, avoid fork-safety questions, share the results dict directly, and handle Ctrl-C better. `--executor process` exists as a one-word switch if this ever needs re-proving.

- **NOTE FOR M3:** this stops being true the moment real work moves into Python. LightGBM and PyTorch are fine (C++ inner loops, GIL released). A pure-Python CST parameterization of 1,600 airfoils is not — that one wants processes.

`submit` + `as_completed` rather than `map`, i.e. dynamic rather than static scheduling, because runtimes span 0.6s to the timeout. See below.

### The straggler problem, and what it costs

Progress trace

```
 25/100    4.0s   6.22 job/s
 50/100    6.5s   7.72 job/s
 75/100    8.1s   9.22 job/s
100/100   33.3s   3.00 job/s
```

Jobs 1-75 took 8.1s. Jobs 76-100 took 25.2s. One airfoil (`ag47c03`) hung and held a worker for the full 30s timeout while the other nineteen ran dry.

So: **33.3s is ~8s of work plus ~25s waiting on one straggler.** True throughput was tracking ~9.2 job/s, and the 9.2-minute extrapolation for M2 is pessimistic — the tail is one hang, not a per-job cost.

**ACTION:** lower the case timeout to 10s. The timeout is now a SCHEDULING parameter, not just insurance. Every hang costs a worker-slot for its full duration at the end of the batch. Median sweep at N=160 is 0.84s; 10s is still a 12x margin over the median and cuts straggler cost by two thirds.

Open question for M2: with ~1,650 jobs at 5 Re, hangs will not all land at the end. Worth checking whether the tail is still visible at that scale or whether it averages out.

### Population numbers (first real ones)

The M1 set of 20 was hand-picked to be pathological. This is 100 arbitrary UIUC airfoils, and these are the numbers the data card should quote:

- **91.1% convergence** (3,737/4,100) vs 76.1% on the M1 set
- **Retry recovered 63/154 attempts = 41% hit rate**, and 1.5% of all rows. Far better than the 8 recoveries on the M1 set. On this evidence the retry earns its place properly, not marginally.
- 1 hang in 100 at N=160. Session K saw zero hangs in 20 at N=160, so this is the first. 1% is livable given the timeout catches it.
- `ag47c03` is the only hang so far at N=160. Worth checking at M2 whether hangs correlate with anything (thickness, point count, camber) — if they do, that is a cheap pre-filter; if they do not, the timeout is the only defense.

### Incidental finding

`2032c` fails the entire down sweep from -5.0 to -3.5, then converges from -3.0 inward. A contiguous failure block at the FAR end of the sweep. Because `down` marches outward from -0.5, the first failure in march order is -3.5; the retry attempted that one, failed, and stopped. Correct behavior, but worth remembering when reading where the residual ~9% lives — the retry by design never touches the far end of a long failure block.

### Phase 0 status

All four M1 open items are now closed or decided:

1. Sweep direction / INIT / cold-start retry — **DONE** (Session K)
2. Exclusion criteria — thickness floor/ceiling stand; point-count **WITHDRAWN**. Sunday's session.
3. Alpha ceiling — **STILL OPEN.** The only remaining M2 unknown.
4. Parallelism — **DONE.** 5.5x, equivalent, clean.
5. Plus, from Session K: N=160 fixed, per-case timeout demonstrably load-bearing.

M2 remains slipped to Sun Sep 13 by design. Nothing about today changes that; it just means the September week is data card and analysis rather than debugging.

## 2026-08-24 — Alpha ceiling: no global cap

- Keep α ∈ [−5, 15]. 63/96 airfoils stall in range, peaks 2.5°–14.5°, median 12.5°; a 12° cap would keep 86.6% of rows but discard the CL peak of 33 airfoils.
- Instead: `post_stall` derived per (airfoil, Re) at load time, ~8% of rows.
- Fiction is a separate, airfoil-level problem — `valley_depth` > 0.05, which gives `fx79w660a` 0.1545 against ≤0.010 for every other M1 airfoil. QC lives in a downstream pass, not in the driver, so thresholds can be revised without regenerating.

## 2026-09-07 — M2 start! Session 0 completed

- Reviewed latest GIT
- Rerun preflight for verification
- Now `resolve_xfoil_bin` in `xfoil.py` and `N_PANELS_DEFAULT=160` global
- Main `xfoil.py` now calls preflight or `panel_scan` (sensitivity study with number of panels on NACA0012)
- Always run `uv run python` instead of `python3`

## 2026-09-08 — Session M (cont.)

- A2/A4 landed. par=ser on f1–8, f1–16 identical `batch_derisk.csv` — refactor behaviour-preserving on real data. Retry 63/154 unchanged at `RETRY_TIMEOUT_S=3.0`, so no retry was near the old 15 s ceiling; change cost zero rows.
- Wall 13.2 s / 132.8 s = **10.1× on 20 workers** (was 5.5× on Aug 21; tighter retry timeout on the 91 non-recovering retries, plus warm cache). M2 extrapolation **~18 min**. Straggler tail still visible (rate falls 9.86 → 7.58 on the last quarter, `ag47c03` at 10 s) but should wash out at 8,250 jobs. Serial rate rises monotonically 0.46 → 0.75 job/s across the run — the alphabetically-first 25 airfoils are a slower workload, so per-job extrapolation from `--limit 100` is conservative.
- `te_gap` fixed and audit rerun. Column was circular — recorded only when `is_blunt_te` was already true, so its minimum was the threshold. Now always measured, plus `te_dx`/`te_dy`. Distribution: median exactly 0, no bimodality across 0.001–0.02 (502/395/135/37/16), so 0.005 is arbitrary. **Blunt TE is a descriptor, not an exclusion** — XFOIL handles finite TE thickness; no airfoil excluded on it. `naca1.dat` identified as `NACA-1 COWL`, a nacelle inlet profile: single surface, (1,1)→(0,0), te_gap = √2. Not an airfoil. Largest blunt TEs (`ah93w480b` 0.234 @ 48% t/c, `fx79w660a` 0.085 @ 66%, `fx79w470a` 0.064 @ 46%) are the thickest sections — same population the 30% ceiling removes for mode 3 fiction. Check the correlation Thursday.

## 2026-09-09 — qc_polars.py written

- Creates a quality control with statistics for each airfoil, Re pair. From the `rows.csv` into a `qc.csv` with airfoils x Re rows, matches meta ordering

## 2026-09-10 — Config and manifest

- **Ncrit.** Was never set, so every run to date used XFOIL's default of 9 implicitly. Now explicit via `VPAR` / `N {NCRIT}` in `build_keystrokes`, module constant beside `N_PANELS_DEFAULT`, recorded in `meta`. **Preflight unchanged at 0.5580**, which confirms 9 was already in force — a documented decision replacing an inherited default, with proof they're the same. `iters=200` also now in `meta` (XFOIL's own default is 10, so this materially changes what "converged" means). Keystroke string eyeballed: all four load-bearing blank lines present, `INIT` between sweeps only.
- **Plumbing.** `load_airfoil_profiles` into the package; `run_batch.py --airfoils` reads a filename list, `#` comments stripped, overrides `--limit`. `run_m1.py` deleted — D1 closed.
- **Re de-risk**, 20 M1 airfoils × 5 Re, 100 jobs, 20.4 s, 77.0% converged, 10 hangs (all `m7` / `rc0864c` / `fx79w470a`). **Re = 1e6 reproduces `m1_polars_sweep.csv` exactly** on `converged`/`cl`/`cd`/`cm` — regression check on every edit since Monday.

|Re|conv|slope (R²≥0.95)|median R²|truncated|
|---|---|---|---|---|
|1e5|78.5%|0.1250 (n=16)|0.9631|6/19|
|3e5|70.7%|0.1112|0.9922|6/18|
|1e6|76.1%|0.1073|0.9989|9/18|
|3e6|79.4%|0.1100|0.9998|13/18|
|1e7|80.2%|0.1113|1.0000|13/17|

- **Grid decided:** 1e5, 3e5, 1e6, 3e6, 1e7. Half-decade spacing, keeps 1e6 so all prior baselines stay comparable. Convergence is U-shaped with its minimum at 3e5, not at the low end — the feared low-Re collapse did not happen.
- **Finding 1 — the Re=1e5 slope anomaly is physics, not a bad fit.** Median 0.1250/deg survives dropping every fit with R² < 0.95 (16 airfoils), and sits _above_ the inviscid thin-airfoil value of 0.1097, which viscous effects cannot produce. Laminar separation bubbles: the bubble shortens with incidence, acting as added camber. Median R² falls to 0.9631 with 3 airfoils under 0.95, so the curve is measurably less linear too. `slope_r2` is what distinguished this from a fitting artifact. **Data card: `slope_linear` needs `slope_r2` beside it below ~3e5.**
- **Finding 2 — truncation runs opposite to expectation.** Groups with `a_clmax == a_max_conv` rise from 6/19 at 1e5 to 13/17 at 1e7; median `a_clmax` reaches 15.0 (the sweep ceiling) at Re ≥ 3e6. Stall moves to higher alpha as Re rises, so **α ≤ 15° is the binding constraint at high Re, not convergence.** Keeping α ∈ [−5, 15]: extending to 20° costs 24% runtime, reopens the Aug 24 decision, and pushes thick sections deeper into mode 3 fiction. `cl_max` is a derived quantity — a model that predicts CL(α) gives it wherever the curve is captured. **Data card rule: `cl_max` is a stall value only when `a_clmax < a_max_conv`; report the fraction per Re.**
- **Finding 3 — A3 did not materialise.** Retry attempts are flat across Re (37/33/27/23/36), total retry wall 5–14 s per 20 jobs. The worry that scattered low-Re failures would multiply contiguous failure runs and blow up the cascade is not borne out. `RETRY_TIMEOUT_S = 3.0` holds.
- **Manifest.** `build_manifest.py` → `configs/airfoils_m2.txt` (+ `m2_included.csv`, `m2_excluded.csv`). **1,665 → 1,628 accepted, 8,140 jobs.** Screens: multi_element 4, not_normalized 9, open_contour 3, too_thin 16, too_thick 12, no_thickness 1 — overlapping, 37 distinct. `c_not_normalized` must be `~is_normalized`, not `(x_min<0)|(x_max>1)`: the boundary test flagged 76 files on seventh-decimal digitisation noise (`naca23012` among them) while missing the five sub-chord slotted elements that sit _inside_ [0,1] without spanning it. `no_thickness` fires only on `naca1`, where the LE is the last point so the surface split is undefined.
- Every criterion is geometric and a priori. `m7` and `rc0864c` hang at some Re and not others and stay in — excluding on solver outcome would void the convergence rate the data card reports.
- Extrapolation from the de-risk says 28.1 min, pessimistic (that set is deliberately pathological, 10 hangs in 100 jobs). **Budget 20–45 min tomorrow.**

## 2026-09-10 — M2 dataset v1 generated

- Smoke test 51 airfoils × 5 Re: 10,455/10,455 rows, 0 exceptions, 90.7% converged, 39.9 s. Schema confirmed on real multi-Re data.
- **Full run: 1,628 airfoils × 5 Re = 8,140 jobs → 333,740/333,740 rows, 0 exceptions, wall 864.6 s (14.4 min), 9.41 job/s sustained on 20 workers.** 40 MB rows + 2.6 MB meta. `pgrep xfoil` empty, 0 orphan temp dirs.
    - **Convergence 88.6%** (295,653/333,740). Sits between the 91.1% single-Re figure and 77.0% on the pathological M1 set — plausible for a real population across five Re.
    - **Hangs 346/8,140 = 4.25%**, up from 1/100 at Session L. First measurement with Re spread. At 10 s each ≈ 58 worker-minutes, ~20% of total worker time, fully absorbed by the timeout.
    - **Retry 8,039/14,938 recovered = 53.8%**, 1.84 attempts/job, against 41% and 1.5/job at single Re. **A3 resolved from the opposite direction to the one feared**: retry cost did not explode, and the retry earns its place _more_ at multi-Re than at 1e6 alone.
    - **Session L's straggler-tail question: answered, it washed out.** Rate reached ~9.5 job/s by job 1,500 and held. Final 15 jobs took 8.6 s — 1% of wall, against 75% at `--limit 100`. Spreading hangs across 8,140 jobs rather than bunching them in the last 25 is the whole effect.
    - Extrapolation line now self-consistent: predicted 14.6 min for 8,250 jobs, actual 14.4 for 8,140.

## 2026-09-12 — QC analysis

- **`cl_zigzag` and the low-Re oscillation.** Found while inspecting `wandering_cd` plots: CL and CD oscillate period-2 at the alpha grid spacing on many Re = 1e5 polars. Added `zigzag()` — `mean|d2| / (2·mean|d1|)`, scale-free, 0 for a line and 1.0 for a pure sawtooth — **evaluated only on evenly-spaced triples**, because dropouts alone score 0.21 on a straight line with 14/41 points missing, and dropouts co-occur with the suspected oscillation. Population medians: **0.253 at 1e5, 0.105 / 0.065 / 0.045, 0.030 at 1e7.** No bimodality (third metric in a row — `te_gap`, `valley_depth`, `cl_zigzag`), but high Re supplies an empirical null: undisputed polars score 0.02–0.05, so a 1e5 group at 0.47 is 10–20× a clean measurement rather than being judged against an invented cut.
    
    **Geometry exonerated:** 357 airfoils are smooth at 1e7 (< 0.05) and sawtooth at 1e5 (> 0.3); exactly 1 of 1,554 sawtooths at 1e7. Monotone decay with Re on the same file, same panels, same keystrokes.
    
    **Cold-start test** (one XFOIL process per alpha, no warm start) on the six worst at 1e5: zigzag 0.93–1.02 → 0.62–0.95, ~20% reduction, still 15–30× the high-Re null. **The oscillation is an XFOIL property at low Re, not a sweep artifact.** Consistent with laminar-separation-bubble reattachment being hypersensitive to incidence and resolved onto discrete panel nodes. Session K's protocol is not implicated; **no regeneration.**
    
- Data card: `cl_zigzag` ships as a per-group reliability column with the high-Re distribution as the published null. M3 loader can filter or weight on it. **This is the column that matters most for M3** — the oscillation is deterministic, so a flexible model will fit it and validation split from the same sweeps will not reveal the error.
    
- Open for M4: cold start appeared to converge _better_ than marching on 2 of the 6 severe cases (18→26, 27→32 of 41). If that holds on the subpopulation, a Re-dependent protocol is worth testing. Not an M2 change.
    

## 2026-09-13 — Data card

- Data card completed.
- M2 finished

## 2026-09-14 — M3 start

1. **Geometry = Kulfan CST, 18 numbers, via AeroSandbox.** The CST-vs-NeuralFoil question collapses: NeuralFoil's own input _is_ 8-per-side CST plus the leading-edge modification and TE thickness — 18 parameters. `from aerosandbox.geometry.airfoil.airfoil_families import get_kulfan_parameters, get_kulfan_coordinates`. One representation for everything, and the NeuralFoil benchmark becomes apples-to-apples on inputs. Raw or resampled coordinates: not in v1.
    
2. **Split = 5 folds grouped by airfoil, seeded, frozen to disk — and committed.** `configs/m3_folds_v1.csv` with `(airfoil, fold)`, next to `configs/airfoils_m2.txt`. `data/` is gitignored and regenerable; the fold file is the one data artifact that must _not_ be — it's the reproducibility anchor for every M3 number, and 1,628 rows costs nothing. GBM, MLP and NeuralFoil are all scored on the same test airfoils, or the comparison means nothing. Known residual leak: near-duplicate geometries (`naca0012`, `n0012`, …) can straddle folds. Not fixed this week — _measured_ in week 3 and stated in the write-up.
    
3. **Rows = converged only. Targets = cl, log10(cd), cm.** cd spans more than an order of magnitude; a linear-cd model spends its capacity on the drag bucket at low Re and gets the polar's floor wrong at high Re. Train on the log, report on cd in original units. No training on NaN rows, no imputation.
    
4. **Inputs = 18 CST + log10(Re) + α.** Twenty features. No engineered thickness or camber yet — a GBM can find them; add only if week-3 error analysis says so.
    
5. **Metrics = MAE (Mean Absolute Error) and RMSE (Root Mean Squared Error) per target, per Re and overall — with a floor.** Floor = per-(Re, α) mean over the training airfoils. A GBM number without that floor tells nobody whether geometry was learned. R² goes in the table but never leads.
    
6. **`cl_zigzag`: don't filter yet, stratify — using the card's own threshold as the named bin.** Data card §8 suggests `oscillating = cl_zigzag > 0.148` (the high-Re 99th percentile) and leaves the choice to the consumer. So: report held-out error by Re, by `cl_zigzag` quintile, _and_ above/below 0.148, plus by `converged_via` (`march` vs `cold_retry` — §7.5 says the retry label is a protocol property; this table says whether those rows are noisier). Whether to weight or drop is a week-2 decision made from that table, against the card's threshold, not from intuition.
    
7. **Out of scope for week 1, written down so they stop nagging:** BL-state outputs (the coefficient route is what the M2 schema is — settled); hyperparameter search; leave-one-Re-out; MLflow/DVC (M4); any change to the geometry representation.
    
    **7a. The convergence classifier — deferred, not dismissed.** Data card §8 says _use the failures_, and it's right: the M3 definition of done is Cl/Cd/Cm, but a LightGBM binary on `converged` is the same pipeline with a different target and all 333,740 rows, and it's the honest answer to NeuralFoil's `analysis_confidence`. Week-3 candidate if you're ahead. One subtlety the card already flags for it: in a `timed_out` sweep, unconverged rows above the hang are _unattempted_, not failed — they must be masked or labelled separately, or the classifier learns the timeout.
    

## Session B — CST-18 geometry features (Mon 14 Sep)

M3 week 1. Sessions A and B in one evening. `scripts/fit_cst.py`, 1,628 airfoils fitted in 0.9 s.

### Decision: geometry is Kulfan CST-18, via AeroSandbox

8 weights per side + `leading_edge_weight` + `TE_thickness` = 18 numbers. `get_kulfan_parameters(..., N1=0.5, N2=1.0, method="least_squares")` from `aerosandbox.geometry.airfoil.airfoil_families`, aerosandbox 4.2.8 (pinned).

Not a hand-rolled implementation, on purpose: NeuralFoil's networks were trained on parameters produced by this exact code. Our own fit would be mathematically fine and still sit slightly off its input distribution — different normalisation, LEM convention, negative-TE handling. Session F's benchmark is only apples-to-apples because both sides come out of the same fitter.

Three API facts worth keeping:

- `use_leading_edge_modification` is **silently ignored** under `method="least_squares"` — the LEM column is unconditionally in the least-squares matrix. The flag is only read in the `"opti"` branch. LEM on is what we want anyway, but never set it False and believe you got 17 parameters.
- `normalize_coordinates=True` (the default) also **rotates** — `Airfoil.normalize()` translates, scales and rotates to align the chord line. We therefore normalise explicitly, record the transform, and pass `normalize_coordinates=False`. See the rotation finding below; this is the only reason we can see it at all.
- `method="least_squares"` silently refits with TE thickness pinned to zero if the first solve returns a negative value. `te_thickness == 0.0` exactly means that fallback fired.

One parser, not two: `load_coordinates` calls `uiuc_io.load_dat`, the same reader the driver and the audit use.

### Gates (n0012.dat)

```
symmetry   max|u + l| = 4.02e-15        (machine precision; a symmetric
le_weight  -8.45e-16                     coordinate set makes the least-squares
te_thick   0.00255                       problem exactly antisymmetric)
fit_max_dy 1.21e-04
NeuralFoil CL = 0.5580  at alpha=5, Re=1e6
CL(0, 5, 10) = -5.8e-16, 0.5580, 1.0837   -> slope 0.1116 then 0.1051 /deg
```

`te_thickness` checks out analytically: the NACA 4-digit thickness equation at x=1 gives 0.00126 per side, i.e. a 0.00252 gap, against 0.00255 fitted. So `n0012.dat` is a faithful digitisation of the analytic section and the TE parameter is real.

**Caveat on the NeuralFoil number, found later the same evening.** `preflight` calls `run_polar_naca("0012", ...)` — XFOIL's _internal_ 4-digit generator, not `n0012.dat`. So 0.5580 belongs to the analytic section, and this gate compared a CST fit of the Selig file against it. Valid as a gate (same airfoil to within digitisation, per the TE agreement above), but the 4-dp match spans two geometries _and_ two solvers. That is coincidence, not confirmation. Do not write it up as "NeuralFoil reproduces XFOIL exactly" — Session F answers the question properly across 8,140 sweeps.

CL(0) = 0 is also not independent evidence: NeuralFoil embeds the symmetry architecturally, so a symmetric section returns exactly zero by construction. The two non-zero alphas carry the gate.

### Fit quality

`fit_max_dy` = max |Δy|/c between the original and the CST reconstruction, interpolated onto the original's own x-stations.

|quantile|fit_max_dy|
|---|---|
|floor (n0012)|1.2e-4|
|median|6.1e-4|
|p90|1.6e-3|
|p99|5.0e-3|
|max|1.2e-2 (goe388)|

**The comparison that matters:** the panel study found a median CL spread across panel counts of 0.0017. For most of the corpus the CST fit perturbs the geometry less than the paneling choice already does. CST-18 is adequate as a v1 representation, and that's the sentence for the write-up.

Worst 10: `goe388`, `goe451`, `goe802a`, `e1212mod`, `goe481`, `goe802b`, `dbln526`, `e558`, `naca6412`, `e857`. **Six of ten are Göttingen sections** — 1920s wind-tunnel airfoils, hand-digitised from plots decades later, few points and visible kinks. The residual is measuring digitisation noise, not a limit of the parameterisation. `goe802a`/`goe802b` appear together with identical rotation, which is the same section twice failing the same way.

### FINDING: coordinate-frame mismatch between geometry and labels

`normalize()` rotates each section to align its chord line. **The driver sends no `NORM`** (confirmed: `grep -rn "NORM" src/ scripts/` is empty, and `xfoil.py` is the authoritative keystroke source). So XFOIL measured α in each file's own raw frame, while the CST parameters describe a rotated section.

|\|Δθ\||airfoils|
|---|---|
|> 0.05°|334|
|> 0.1°|223|
|> 0.25°|87|
|> 0.5°|65|
|> 1.0°|30|
|> 2.0°|6|

Max 3.67° (`stcyr234`). At 0.11/deg that is a CL offset near 0.40 for that airfoil — 10–40× whatever the GBM's typical error will be. The fits themselves are fine (2e-4 to 1.8e-3); this is a frame mismatch, not a fit-quality problem.

The names are coherent: `eiffel385`, `daytonwrightt1`, `curtisc72`, `stcyr234`, `n22`/`n24`, `rhodesg34`/`g36` are 1910s–20s sections from an era when airfoils were commonly defined against a flat lower-surface datum rather than a modern chord line. `sc21006`/`sc21010` are NASA supercritical sections, where heavy aft camber puts the TE well off the LE–TE line. Two mechanisms, one symptom.

**Carried as metadata, not as a feature.** A model given `norm_rotation_deg` would learn to correct an artifact of two disagreeing coordinate frames rather than learn aerodynamics.

**Untested.** The decisive check, ~5 min: ask NeuralFoil for CL at α=0 from `stcyr234`'s normalised parameters, compare against our XFOIL CL at α=0 and at ∓3.67°. Whichever alignment matches settles sign and mechanism.

**Prediction for Session E (Fri):** these airfoils will dominate the worst out-of-fold errors, and will do it at _high_ Reynolds number on smooth polars — not at 1e5 where trouble is expected. If the worst-20 comes back full of Göttingen and Eiffel sections rather than high-`cl_zigzag` cases, this is why.

### Also established

- **Paneling is live, not aspirational.** `_pane_block` emits `PPAR / N 160 / PANE`, appended to `LOAD` in `run_polar_from_dat`. `--panel-scan` exists specifically to prove PPAR isn't a no-op. The data card's `n_panels = 160` is a fact.
- **XFOIL solved a repaneled geometry.** 160 nodes, while UIUC point counts run ~30 to ~660. For a 30-point file XFOIL splined 30 points up to 160 nodes while the CST fit used the same 30 — two different interpolations of a sparse section. Candidate explanation if sparse airfoils appear in Friday's worst-error list; `point_count` is already in `uiuc_audit.csv` to test it.
- **No Lednicer headers in the corpus.** `header_stripped` is False for all 1,665, and `first_line_numeric` is True for exactly one file — `30p-30n`, already excluded as multi-element. The strip stays in `load_coordinates` as a guard so fit and audit handle the case identically rather than by coincidence.
- `30p-30n` failing three independent screens (x_max 1.13, not Selig-ordered, numeric first line) is small evidence the exclusion criteria agree with each other.

### Repo

- Join key is `<name>.dat` — the driver wrote `airfoil` with the suffix, the manifest holds bare stems. The assertion against `m2_polars_v1.csv`'s airfoil set caught this before the loop; without it Session C would have joined zero rows, Session D would have reported GBM ≈ floor, and Thursday would have gone to hunting a modelling bug that was a string suffix.
- The manifest has a 10-line `#` header. Unfiltered, those became airfoil names and would have failed as `FileNotFoundError` into a tidy "1628 fitted, 10 failed" that looks almost right.
- `xfoil_keystrokes.py` → `notebooks/xfoil_keystrokes_manual_recording.py`. It was the manual recording of keystrokes typed into XFOIL by hand, superseded by `xfoil.py`, and it read as authoritative sitting in `src/`. Same hazard as Session L's untracked driver. Kept, because it's the provenance record for how the keystroke sequence was derived.

### Open for tomorrow (Session C)

- `stcyr234` alignment check — 5 min, settles the rotation question
- Is `fit_max_dy` correlated with `point_count` or thickness? Join to `uiuc_audit.csv`. If the worst residuals are thin sections it interacts with the hang finding (11.3% at t/c ≤ 6%)
- Then Session C proper: frozen folds → `configs/m3_folds_v1.csv`, committed

## 2026-09-15 Sessions C + D — folds, dataset, first GBM 

Both of Wednesday's sessions plus Thursday's, done Tuesday. Week 1 is a day ahead.

---

### Session C.1 — frozen split

`scripts/make_folds.py` → `configs/m3_folds_v1.csv`, committed.

1,628 airfoils, `np.arange(n) % 5` shuffled with `default_rng(42)`, sizes [326, 326, 326, 325, 325]. Shuffling the fold _ids_ rather than the names keeps the array aligned to the manifest by position — no argsort round-trip.

In `configs/`, not `data/`: `data/` is gitignored and regenerable, and this file must not be. Every M3 number is keyed to it. The script refuses to overwrite an existing fold file — deleting it has to be deliberate, or bump to `_v2`.

Not `GroupKFold`: it doesn't shuffle by default, and the manifest is alphabetical, so `ag03`/`ag04`/`ag05` — a design family — would land in one fold together. Doesn't leak, but makes folds non-exchangeable and ruins the fold-to-fold spread as a variance estimate.

**NumPy caveat:** stream stability is guaranteed for legacy `RandomState`, not for `Generator`. `seed=42` is documentation of how the file was made; the committed CSV is the anchor.

---

### Session C.2 — the dataset

`scripts/build_dataset.py` → `data/processed/m3_dataset_v1.parquet`.

**295,653 rows — exactly the data card's number**, through four joins and a converged filter. Strongest available evidence that nothing quietly dropped.

```
1612 airfoils (1628 manifest - 16 dead)   20 features   3 targets
per fold: [59476, 59135, 59677, 58530, 58835]
per Re:   1e5 58217 | 3e5 56980 | 1e6 58771 | 3e6 61113 | 1e7 60572
converged_via: march 287614, cold_retry 8039
cd: min 0.00143, median 0.01257, max 0.25214   (factor of 176)
```

Fold row counts vary <2% despite folds being balanced by _airfoil_ count — airfoils differ in how many rows converge. Small enough that per-fold metrics need no weighting.

The cd range is Monday's `log10(cd)` decision vindicated with a number: a linear-cd model would put nearly all its squared error on the high-drag tail.

Mildly surprising: convergence dips at 3e5, not 1e5. Possibly noise. Session E will say.

#### FINDING: 16 airfoils converged nowhere

0 of 205 rows, across all 5 Re and 41 α.

```
bw050209 dsma523a e340 e341 fx3 fx61140 fx61163 fx62k131 fx63147
fx69274 goe451 kenmar la203a marsden mh150 strand
```

**Not thinness** — t/c runs 4.4% to 27.9%, and four are thicker than 27%. My first guess (thin sections, echoing the 11.3% hang rate at t/c ≤ 6%) was wrong.

**Mostly not hangs either**: 65 of their 80 sweeps failed outright, only 15 timed out. XFOIL ran to completion and found no solution at any α.

The signal is in the file properties. Five `fx6*` files share `point_count = 97`; three others share 101 — same digitisation batch. `goe451` is also the 2nd-worst CST fit in the corpus (1.07e-2). Suspect surface quality: XFOIL's panel method is sensitive to kinks and to poor LE resolution, and a bad initial paneling fails everywhere rather than at the extremes. Untested — check `le_relative_pos` and the x-spacing of `fx61140.dat`.

This belongs in the data card. §6 reports 88.6% row convergence; "16 airfoils produced nothing at all" is a different and more useful fact for a consumer.

Asserted as a **set, not a count**. A count catches a change in how many; only the set catches a swap — 16 in, 16 out, different names, same count, different dataset.

#### Two stall columns

`rows_above_peak` is per `(airfoil, re)`, so `> 0` broadcasts to all 41 rows and means _this sweep reached stall_ — a row at α = −3° in a sweep stalling at 12° would get True. That's a real cut but it isn't "post-stall rows", and the name promised the latter.

- `sweep_reaches_stall` — per sweep, from `rows_above_peak > 0`. 137,476 rows.
- `post_stall` — per row, α above its own sweep's cl peak, located among **converged rows only**. 19,140 rows.

14% of stalling-sweep rows are actually post-stall, which is the right shape — most α in any sweep sit below the peak. Equal counts would have meant the index map wasn't aligning.

---

### Session D — floor vs GBM, fold 0

`scripts/train_gbm.py` → `results/m3_fold0_v1.md`.

Floor = per-`(re, alpha)` mean over the **training** airfoils only. Not the full dataset: the floor estimates 205 numbers from data, and including test airfoils would score predictions against rows that helped produce them — inflating the denominator and making the GBM look _worse_ than it is.

Nested val split, by airfoil, 1030/258/324. Early stopping chooses the tree count from validation error, so an airfoil in both train and val makes that choice against rows the model has seen.

```
                          mae                rmse               ratio
model                   floor       gbm     floor       gbm       mae
cl                   0.187807  0.061274  0.241693  0.095735     3.065
cm                   0.039836  0.010916  0.052170  0.016105     3.650
log10_cd             0.098066  0.054878  0.136659  0.084147     1.787
cd (original units)  0.005903  0.003296  0.014093  0.008828     1.791
```

**First run hit the 2000-tree ceiling on all three targets** — early stopping never fired, so those numbers were a lower bound, not a measurement. Raised to 20000; stopped at 3282 / 2562 / 2912. Ratios moved 3.02 → 3.07 on cl. Converged; 3.0 is the real number.

**I predicted order 10 on cl. It's 3.0.** Recording that rather than reframing it.

What 0.061 MAE on cl means in judgeable units: at 0.11/deg it's equivalent to getting α wrong by 0.55°. It's ~36× the 0.0017 median CL spread across panel counts, so this is model error, not a data noise floor.

Better framing than the ratio: the floor's 0.188 **is** the airfoil-to-airfoil spread of cl at fixed (Re, α) — mostly camber. The GBM removes about two thirds of it.

#### Feature importance says the join is sound

For cm the top four are `l7`, `u7`, `l6` — aft-most CST weights — _ahead of_ α. Aerodynamically correct: quarter-chord pitching moment is driven by aft camber and loading, and α barely moves it for a thin section. The model found that from data. A broken geometry join would have α and Re alone at the top of all three lists. For cl, α leads the next feature 20:1, also correct — α moves cl by ~1.5 over the sweep, geometry by maybe 0.5.

#### FINDING: the error is structured, not concentrated

```
post_stall   False 0.0583 (55574)   True 0.1039 (3902)

re           1e5 0.1009 | 3e5 0.0588 | 1e6 0.0521 | 3e6 0.0499 | 1e7 0.0468

cl_zigzag    (0.0002, 0.0239] 0.0374
             (0.0239, 0.0431] 0.0477
             (0.0431, 0.0718] 0.0511
             (0.0718, 0.138]  0.0675
             (0.138,  1.007]  0.1028
```

Post-stall rows are 1.8× worse but only 6.6% of the test set — excluding them entirely moves overall MAE 0.061 → ~0.058. **The disappointing number survives the obvious excuse.**

The two monotone gradients are the content, and they're probably one phenomenon:

- `cl_zigzag` bottom→top quintile: 0.037 → 0.103, factor 2.7, monotone across all five bins.
- Re 1e5 → 1e7: 0.101 → 0.047, factor 2.2.

Separation bubbles live at low Re, and `cl_zigzag` measures exactly the oscillation they cause. **`cl_zigzag` is deterministic** — a fixed property of the sweep — so this is not the model failing to fit noise. It's real signal that CST-18 + α + Re does not determine. Either the representation is too coarse to predict where the bubble reattaches, or it genuinely isn't a function of these 20 inputs.

Monday's stratify-don't-filter decision is what produced this table instead of an intuition.

**The bottom quintile, 0.037, may be the more honest headline** — what the model achieves when the flow is well-behaved. The aggregate is dragged up by cases that may not be learnable from this input at all.

---

### Still open

- `stcyr234` alignment check — 5 min, settles Monday's rotation finding
- Is `fit_max_dy` correlated with `point_count` or t/c? Join to `uiuc_audit.csv`
- Spot-check `fx61140.dat` x-spacing and `le_relative_pos` for the dead-16
- Data card: add the 16 dead airfoils, and the `norm_rotation_deg` population

### Week-2 decisions this creates

- **Do not weight or drop by `cl_zigzag` reflexively.** The gradient is monotone and the top quintile is only 2.7× the bottom — that's a hard-cases problem, not a corrupt-labels problem. Dropping it would improve the headline number by hiding the part of the physics the surrogate is worst at.
- MLP input standardization: CST weights are O(0.1), `log10_re` is O(6), α is O(10). Trees don't care; an MLP will.
- Multi-output worth testing: cl and cm are physically coupled and currently get three independent fits.

### Session E prediction, restated

Monday's rotation finding predicts the worst out-of-fold airfoils will be Göttingen/Eiffel sections at **high** Re on smooth polars. Tonight's table points the other way — at low-Re oscillators. Friday's worst-20 adjudicates. Both could be true; they'd be visible in different cells.

## 2026-09-16 Session E + F setup — five folds, error analysis 

Week 1's Friday block, done Wednesday. `scripts/run_cv.py`, `scripts/analyze_cv.py`, `scripts/qc_cross_re.py`, `scripts/eval_neuralfoil.py`.

---

### The five-fold run

105 seconds, not the 15 minutes I estimated. Iterating on this is cheap — worth knowing for week 2.

Fold 0 reproduced Session D exactly (3282 trees, cl MAE 0.06128). The pipeline is deterministic end to end.

```
cl        gbm 0.06152   floor 0.19532   ratio 3.17
log10_cd  gbm 0.05399   floor 0.09960   ratio 1.84
cm        gbm 0.01082   floor 0.04147   ratio 3.83
```

**Per-fold cl MAE: 0.0574 to 0.0640, ±5% around 0.0615.** The estimate is solid. **In week 2, a GBM-vs-MLP difference under ~0.003 is fold noise, not a model difference.** Write that threshold down before running the MLP, not after.

Tree counts wander 1216–4002 while MAEs barely move — early stopping is finding a broad flat optimum, so these hyperparameters are not delicately balanced and tuning probably buys little.

---

### FINDING: the lift-curve slope check passes, and it was the real test

|Re|slope_true|slope_pred|error|
|---|---|---|---|
|1e5|0.1209|0.1233|+0.0023|
|3e5|0.1116|0.1139|+0.0023|
|1e6|0.1100|0.1101|+0.0001|
|3e6|0.1099|0.1093|−0.0006|
|1e7|0.1105|0.1097|−0.0008|

The model reproduced the **low-Re elevation** — 0.123 at 1e5 against thin-airfoil 0.110 — rather than collapsing to theory. Given that low Re is exactly where its error concentrates, returning 0.11 there was a live possibility. It learned the separation-bubble camber effect from the data.

This is the check a row-wise MAE cannot do: MAE asks whether each point is close, the slope asks whether the predicted _polar_ has the right shape.

---

### My Monday prediction was wrong

I predicted the worst out-of-fold airfoils would be **rotation cases at high Re on smooth polars**. Of the worst 20, only `rhodesg36` (2.29°) and `n24` (2.18°) have meaningful rotation, and **11 of 20 have their worst error at Re=1e5**.

Tuesday's reading wins: this is low-Re separation physics. `norm_rotation_deg` is real but second-order.

Stratified tables confirm it from every angle:

```
cl by Re          1e5 0.1025 | 3e5 0.0597 | 1e6 0.0512 | 3e6 0.0486 | 1e7 0.0468
cl by zigzag Q1-5 0.0370 | 0.0449 | 0.0517 | 0.0677 | 0.1064
cl post_stall     False 0.0583  True 0.1075   (19140 rows, 6.5%)
cl converged_via  march 0.0613  cold_retry 0.0709   (only 16% worse)
```

**`converged_via` answers Monday's open question: cold_retry rows are not a distinct noise population.** 16% worse, 8039 rows. No case for dropping or weighting them. That decision is closed.

The floor is flat across Re (0.186–0.208) while the GBM improves steadily, so the ratio climbs 2.03 → 4.24. **Geometry becomes progressively more learnable as Re rises** — the same story as the slope finding, from the other direction.

---

### FINDING: the two worst airfoils have bad labels, not bad predictions

`s9104` and `s9104BTE`, MAE 0.637 and 0.583, roughly double the next worst.

From the polar figures: `s9104` cl at Re=1e6 sits at 0.5–0.8 over its converged range; at 1e7 it **starts at 1.85 and climbs to 2.8**. A jump of ~1.3 in cl between adjacent Re is not physics — Re moves cl by a few percent in the linear range. cl_max near 2.8 is implausible for a single-element section even allowing for XFOIL's optimism about stall. `s9104BTE` shows the same at 1e7 plus a 3e6 sweep swinging 2.0 → 1.1 → 2.1 across one degree.

These are XFOIL converged-but-nonphysical solutions. **The model is being penalised for failing to predict garbage.**

They are also the near-duplicate pair flagged Monday as a residual fold leak — same section, different TE treatment. Both fail, with near-identical cl_zigzag (0.310, 0.325). A duplicate pair failing identically is evidence the failure is systematic to the geometry, not random solver noise.

`fx62k153` (3rd worst, 0.440) is a **different** failure: predicted curve nearly parallel to truth but offset low by ~0.42 across the whole range. Slope right, intercept wrong — the model thinks it has much less camber than it does. Its CST fit is excellent (5.3e-4), so not a representation failure. Extrapolation: a heavily-cambered Wortmann section with too few neighbours. Note its siblings `fx62k131`, `fx61140`, `fx63147`, `fx69274` are all in the dead-16.

---

### REJECTED: the cross-Re consistency screen

Built `scripts/qc_cross_re.py` to catch the `s9104` failure mode — median |Δcl| at fixed α between adjacent Re, linear window only, measurements never verdicts.

**It does measure something new** (correlation with max `cl_zigzag` = 0.405, so not redundant) **but it fails on the airfoil it was built for.**

- `s9104BTE` ranks **1**. `s9104` ranks **910**.
- Cause: `s9104`'s Re=3e6 sweep converged **nowhere**. Adjacent-pairs-only breaks the chain, so the nonphysical 1e7 sweep is never compared to anything. My design error — adjacent-only avoids folding in two decades of legitimate drift, at the cost of going blind exactly when a rung is missing, and missing rungs correlate with broken airfoils.
- Second flaw: the pairs are not commensurable. Median |Δcl| is 0.0765 for 1e5→3e5 vs 0.0063 for 3e6→1e7, a factor of 12. A raw max across pairs is essentially "how big was your low-Re jump". `n0012` scores 0.093, **above** the population median of 0.0836 — the cleanest airfoil in the corpus looks worse-than-average. Fix would be rank or z-score within pair first.
- Third: `nlf1015` (zigzag only 0.173, jump 0.717) and the 6-series laminar sections `naca653618`/`naca654421` are in the top 20. NLF airfoils genuinely have strong Re dependence — the laminar bucket moves with Re. The screen may be flagging real physics.

**Not promoted to `qc_polars.py`.** Kept as a standalone prototype. The architectural instinct was right — QC belongs in one place, and it would fit the per-(airfoil, re) grain as "Δcl to the next Re rung", NaN at 1e7 — but promoting an unvalidated metric into a signed-off M2 artifact is backwards. It didn't earn it.

---

### DECIDED: no convergence-based exclusion

The screen surfaced something simpler. `fx62k153` has no cross-Re row at all because only Re=1e5 converged.

```
conv_frac quantiles   1% 0.045 | 5% 0.532 | 10% 0.678 | 50% 0.961 | 90% 0.990
n_dead_re             0: 1562 | 1: 33 | 2: 11 | 3: 2 | 4: 4 | 5: 16
s9104        72/205 = 0.351, 1 dead Re
fx62k153      9/205 = 0.044, 4 dead Re
n0012       203/205 = 0.990, 0 dead
```

Considered dropping airfoils with any dead Re. **Rejected**, for the reason the manifest header already states: _"Every criterion is geometric and a priori. Nothing is excluded for hanging or failing to converge."_

Excluding on convergence is selection on the outcome — choosing the population using the very solver being modelled. Train on airfoils XFOIL finds easy and the held-out error estimates performance _on airfoils XFOIL finds easy_, with no warning to anyone handing it a marginal section. `s9104` being the worst airfoil is a finding; deleting it destroys the evidence.

A binary dead-Re rule also can't tell `s9104` (1 dead rung, 72 good rows) from `fx62k153` (4 dead, 9 rows). `conv_frac` separates them cleanly — note the cliff between the 1st and 5th percentile.

**Plan:** carry `conv_frac` and `n_dead_re` as per-airfoil measurements, no verdict. If week-3 error analysis shows error rising sharply below `conv_frac` ≈ 0.5, that becomes a documented reliability boundary in the write-up, which serves a consumer better than an invisible deletion. Stratify-don't-filter, one level up.

---

### Session F — set up, not yet read

`results/neuralfoil_v1.parquet`, 333,740 rows, 6 seconds.

Same CST-18 parameters the GBM uses, same (re, alpha) grid, `n_crit=9`, `model_size="large"`. **Gate: `n0012` @ Re=1e6, α=5 gives CL 0.5580**, reproducing Monday's value through a completely different path — CSV round-trip of the parameters rather than a live fit. The flatten/rebuild is correct.

Evaluated on **every requested α including unconverged ones**, so `analysis_confidence` can be compared against our `converged` flag — a free external check on the convergence label. All 1,628 airfoils including the dead 16: what does NeuralFoil claim about sections XFOIL couldn't solve anywhere?

**Two anomalies to look at tomorrow before anything else:**

- `nf_cd` max is **7.89**. Nonphysical — a flat plate normal to the flow is ~2.
- `nf_confidence` min is **5.6e-308**, a denormal. Something underflowed rather than returning a small number.

Probably the same rows. Find them before computing any comparison table, or they will quietly dominate an RMSE.

**Caveats, recorded now rather than remembered later:** NeuralFoil was trained on XFOIL output very likely including these same UIUC sections, with a different build, different paneling and its own retry policy. It is _expected_ to win nearly everywhere. The interesting cell is anywhere it does not — plausibly low Re, where our labels are the very thing it approximates. It is a reference, not a contest.

It also **inherits our frame mismatch**: the CST parameters were fitted to normalized (rotated) coordinates while XFOIL measured α in raw frames. Same handicap for both models on the 30 airfoils above 1°, so the comparison stays fair — but neither is being scored against its own geometry there.

---

### Also fixed

`polar_figures` gave truth and prediction different colours (each `plot` call consumes one from the cycle), so the legend labelled half the lines. Capture `line.get_color()` from the solid and pass it to the dashed.

### Open

- The two NeuralFoil anomalies, first thing
- `slope_true` should reproduce the QC file's `slope_linear` almost exactly — a free check on the reimplementation, worth doing if any slope number surprises
- `stcyr234` alignment check — still not done, now lower priority since rotation proved second-order
- Data card: the 16 dead airfoils, `norm_rotation_deg` population, `conv_frac`

## 2026-09-17 Session F — NeuralFoil reference

30 minutes. `scripts/compare_neuralfoil.py` → `results/m3_neuralfoil_ref_v1.md`.

---
### The anomalies, resolved

`nf_cd > 0.5`: 186 rows (0.056%). Nonphysical — a flat plate normal to the flow is ~2. `nf_confidence < 1e-6`: 415 rows.

**All 186 nonphysical rows are inside the 415 low-confidence rows.** NeuralFoil self-reports its own garbage. Our GBM has no equivalent capability. Worth a line in the write-up.

Correction to Wednesday's note: 5.56e-308 is not denormal — the smallest normal double is 2.2e-308. It is a saturated sigmoid (`sigmoid(x) ≈ exp(x)` for very negative x; `exp(-707.5)` lands there), i.e. as close to zero as float64 reaches.

---

### Headline: NeuralFoil wins, as expected

```
      gbm_mae    nf_mae   ratio    gbm_median   nf_median
cl    0.06152   0.03367   1.83     0.03741      0.01371
cd    0.003298  0.002442  1.35     0.000974     0.000441
cm    0.010824  0.005162  2.10     0.007033     0.002280
```

Expected and uninteresting on its own: NeuralFoil was trained on XFOIL output very likely including these same UIUC sections, with a different build, different paneling and its own retry policy. It is a **reference, not a contest**.

**Mean/median ratio: GBM 1.64, NeuralFoil 2.46.** NeuralFoil is far more accurate typically but has a heavier error tail relative to its centre — it fails harder when it fails. Combined with the self-reporting above, that suggests a sensible hybrid framing rather than a ranking.

---

### FINDING: the GBM beats NeuralFoil on drag at mid Re

```
cd MAE      1e5        3e5        1e6        3e6        1e7
gbm      0.008535   0.003291   0.002206   0.001620   0.001025
nf       0.003854   0.002772   0.002546   0.002168   0.000952
```

**At 1e6 and 3e6 the GBM wins** — 0.00221 vs 0.00255, and 0.00162 vs 0.00217. Not by much, but across ~120,000 rows. A model trained on 1,600 airfoils outperforming a reference network in a specific regime is plausible: our labels come from a single consistent protocol at exactly those conditions.

**I predicted this cell would be at LOW Re. Wrong again** — GBM win rate on cl is _lowest_ at 1e5 (23.3%) and highest at 3e6 (29.8%). Second prediction miss this week; both in the same direction (overestimating low-Re advantage).

---

### `analysis_confidence`: what it actually is

NeuralFoil's docs: _"queries where flow is sensitive **or** strongly out-of-distribution are flagged"_, intended for constraining during design optimization so designs are robust to small changes in shape and flow.

**Two distinct mechanisms in one scalar**, which is why every correlation we computed came out weak — each signal dilutes the other.

Separation vs our `converged` flag is strong:

```
converged=False   n=38087    mean 0.594   median 0.750
converged=True    n=295653   mean 0.905   median 0.958
```

But it is **not** a convergence predictor and **not** a label-quality screen:

- Low-confidence-but-converged rows (13,133) are topped by `m9`, `naca23024`, `marske1`, `m8`, `e1212mod`, `goe464`, `bambino6`, `b707c`, `goe388`, `goe802b`. **Neither `s9104` nor `s9104BTE` appears** — it does not catch our two worst-labelled airfoils, so it is not a free replacement for the rejected cross-Re screen.
- But `goe388` (worst CST fit in corpus), `goe802b` (6th), `e1212mod` (4th, and the 1.03° rotation case) do appear. The overlap is with **bad geometry**, not bad labels — which makes mechanical sense, since NeuralFoil's input is the same 18 CST numbers and rough coordinates land in a sparse region of its training distribution.

Per-airfoil correlations, all weak, all same sign:

```
                nf_confidence   gbm_cl_mae   fit_max_dy
nf_confidence        1.000        -0.223       -0.203
gbm_cl_mae          -0.223         1.000        0.304
fit_max_dy          -0.203         0.304        1.000
```

`fit_max_dy` ↔ `gbm_cl_mae` = 0.30 is the strongest: CST fit quality predicts our per-airfoil error, ~9% of variance. A namable mechanism, partly vindicating Monday's Göttingen worry — but at a much smaller magnitude than the worst-residual list suggested.

#### Confidence vs Re: flat in the centre, structured in the tail

```
re          5%      25%     50%     75%
1e5       0.140   0.779   0.942   0.973
3e5       0.106   0.927   0.970   0.981
1e6       0.269   0.937   0.957   0.968
3e6       0.622   0.924   0.950   0.961
1e7       0.591   0.902   0.955   0.969
```

Medians essentially constant across two decades — the typical row carries no Re signal. But the 5th percentile runs 0.14 / 0.11 / 0.27 / 0.62 / 0.59: the low-confidence _population_ is concentrated at low Re. 1e5 also has a broader shallow tail (25th pct 0.78 vs ~0.92 elsewhere).

That mixture is why the per-airfoil correlation was only −0.22: averaging over Re blends a small very-uncertain population into a large confident one.

#### Row-level: a coarse flag, not an uncertainty estimate

```
conf_bin        gbm_cl_mae        n
(0.0, 0.5]        0.1223      13133
(0.5, 0.8]        0.1110      15797
(0.8, 0.9]        0.0878      24717
(0.9, 0.95]       0.0593      62041
(0.95, 0.98]      0.0487     146656
(0.98, 1.0]       0.0553      33309
row-level corr: -0.25
```

Monotone across the first five bins (factor 2.5), then **turns up again above 0.98**. Whatever makes NeuralFoil maximally confident is not quite what makes our GBM accurate — possibly very high Re, where it is most certain but our easiest rows already sit near the model's floor.

Row-level correlation −0.25, barely above the per-airfoil −0.22. Both readings are true: the binned view looks like a strong relationship, the correlation says it explains 6% of variance. Within the bottom bin, individual errors still range from near-zero to enormous.

**Supports:** a coarse flag. Below 0.9 confidence — 53,647 rows, 18% of the dataset — expect roughly double the typical error.

**Does not support:** confidence-weighted training loss, or gating predictions. **Record as tested-and-rejected, not future work** — we now have the number that justifies rejecting it.

#### The "sensitive" reading, and why it matters

"Sensitive" in Drela's sense means the _solution_ has a steep derivative w.r.t. small perturbations in shape or condition — near separation onset, bubble reattachment, transition movement. Not "the network is unsure" so much as "the physics here is fragile."

**Consequence: in sensitive regions XFOIL's own answer is less trustworthy too.** A low-confidence row may have a _noisier label_, not merely a harder prediction. Our 0.122 MAE in the bottom bin is partly model error and partly target instability, and **the two are not separable from what we have.**

That is the honest framing, and it is stronger than the reliability-flag story. It also independently kills confidence-weighted training: down-weighting sensitive rows would train the surrogate to be least accurate exactly where a designer most needs a warning.

---

### Bug

`compare_neuralfoil.py` prints the three threshold agreement rates to stdout but only writes the describe table to markdown. Fix before Session G — the agreement numbers belong in the results file. Note any agreement rate must beat 0.886 (the converged base rate) to mean anything.

### Open

- `s9104`/`s9104BTE` bad labels remain uncaught by any automated screen. Cross-Re rejected, `nf_confidence` doesn't see them. Currently a manual finding only.
- Data card additions still pending: 16 dead airfoils, `norm_rotation_deg` population, `conv_frac` / `n_dead_re`.
## 2026-09-21 Session A — Model-agnostic harness; LightGBM is not bit-reproducible

M3 week 2. `scripts/cv_harness.py` new, `run_cv.py` and `analyze_cv.py` modified. Both gates green. No modelling work.

### The refactor

Week 1's `run_cv.py` had LightGBM written into `run_fold`. The MLP has to be scored by the same split, the same validation carve-out, the same floor and the same assertions, and "the same" should mean the same lines of code rather than a careful copy — copies drift. So the protocol moved to `cv_harness.py` and a model is now a function:

```
fit_predict(train, val, test) -> ({target: preds}, diag_or_None)
```

Predictions come back in ORIGINAL target units; the harness never sees a z-score. `run_cv.py` keeps the CLI and holds the adapters (`fit_predict_gbm` now, `mlp` Thursday, `linear` stub for Session F).

`analyze_cv.py` had the OOF path, `results/m3_gbm_v1.md` and the figure names hard-coded. Pointed at an MLP OOF file it would have silently overwritten the GBM report that `m3_week1_summary.md` cites by commit. Now `--oof` and `--tag`; a non-default tag also gets its own `results/figs/<tag>/`.

### GATE 1 — and the finding

The gate as written was `assert_frame_equal(week1_oof, refactor_oof)`. It failed: ~560 rows of `cl_pred` differing, max 4.08e-3.

It is not the refactor. Two runs of the _identical_ script differ from each other by MORE than either differs from week 1:

```
                     rows |d|>1e-6      max|d|
new vs new      cl   1,679             4.08e-03
                cd     287             2.55e-03
                cm     295             2.79e-04
week1 vs new    cl     563             4.08e-03
                cd      93             7.50e-04
                cm       0             1.46e-13
```

Same seed, same data, same file. A refactor bug cannot produce a different answer on consecutive runs of one script.

**What did not move.** All 15 model fits (5 folds x 3 targets) stopped at exactly the same iteration as week 1 — 3282, 2912, 2562, ... down the table. Early stopping compares validation loss across thousands of rounds, so if the split, the validation carve-out or the row order had shifted, every one of those would have shifted with it. And all three MAEs agree to 6 dp: cl 0.061524, log10_cd 0.053985, cm 0.010824.

Note the cm row above: week1-vs-new is 1.46e-13 (i.e. identical) while new-vs-new is 2.79e-4. The pairing is arbitrary, which is what run-to-run noise looks like.

**Suspected cause, UNCONFIRMED:** LightGBM benchmarks row-wise against column-wise histogram construction at startup and takes whichever is faster at that moment; the two sum floats in different orders. `verbose=-1` hides the message that says which it chose. Confirming it means `force_row_wise=True`, which changes `GBM_PARAMS` and invalidates every committed week-1 number to chase 4e-6 of MAE. Not done. Left as a hypothesis.

**Gate replaced** with the two things that are actually invariant: the 15 tree counts (exact) and the three MAEs (to 1e-6). Exact equality was never the right bar — it was a property of one library on one machine, not of the pipeline.

**Consequence.** `results/m3_week1_summary.md` §3.1 and the Session E entry both say the pipeline is deterministic end to end / that fold 0 reproduced exactly. True to ~5 dp and true for tree counts, not bit-exact. Fix the wording in the M3 write-up. It also sets the tolerance M4's "clean clone reproduces M3 metrics" check has to use: it cannot be equality.

Useful ahead of Thursday: the seed study was always going to replace this bar for the MLP. Now it is clear there was never an exact bar to lose.

### GATE 2

`analyze_cv.py` with defaults reproduces the GBM report. It reads the week-1 OOF file and never retrains, so it is pure pandas — none of GATE 1's nondeterminism.

Wrinkle worth recording: the tag is not only in the title, it names the MAE column, and `to_markdown` pads each column to its header width — so `gbm_check_mae` shifts the spacing and the dash rows in every table in the file, and a naive diff comes back 248 lines of pure formatting. Compare with the name restored, spaces stripped and separator rows dropped. Silent. The committed report is never written to.

### Repo hygiene

Two week-1 artifacts were never committed: `scripts/compare_neuralfoil.py` and `results/m3_neuralfoil_ref_v1.md` — every NeuralFoil number in the summary, including §4.3 and §4.5, came out of that script. `results/m3_week1_summary.md` itself was untracked too. The week-1 gate said "every number traceable to a git hash and a config"; these were not. Fixed.

Also: `*:Zone.Identifier` files, NTFS alternate data streams carrying Windows' mark-of-the-web, survive the copy into WSL. Deleted and gitignored. A `git add -A` would have committed them.

7 commits were sitting unpushed. Week 1 existed on one machine only. Pushed.

### Decision: `results/*.parquet` stay tracked

24 MB across three files. They are evidence, not build artifacts: after today's finding, a rerun of `run_cv.py` gives the same MAE and the same tree counts but different bytes, so `m3_oof_v1.parquet` is the only exact record of the predictions behind every week-1 table. One parquet per model per week; do not commit reruns. Revisit at M4, where DVC is the right home.

### GPU

114.8 TFLOP/s against 114.1 at M0 a month ago, capability (12, 0), torch 2.13.0+cu130. Nothing drifted.

### Also done

- `ruff --fix`: 7 dead imports across `check_gpu.py`, `compare_neuralfoil.py`,
  `fit_cst.py` (3), `qc_cross_re.py`, `train_gbm.py`. `fit_cst.py --gates`
  unchanged — symmetry 4.02e-15, te_thick 0.00255, CL 0.5580043715896486,
  identical to Session B. Geometry untouched.
- Three `:Zone.Identifier` files turned out to be TRACKED, committed alongside
  the data card. Deleted; they remain in history, 25 bytes each, not worth a
  rewrite.

### Claude's predictions
1. **cl: the MLP beats the GBM overall, by more than the bar — call it 60/40.** Guess 0.045–0.055. The argument is physical: the camber line is linear in the CST weights, thin-airfoil theory makes α_L0 a linear functional of the camber line, so cl at fixed α is to first order an *oblique linear function* of 18 inputs. A network gets that for free. Trees must build it from axis-aligned splits, in 18 dimensions, from ~1,000 geometries. The 40% is that the same 1,000 geometries let a network overfit shape harder than boosted trees do
2. **Where:** the MLP's margin is widest at high Re and low `cl_zigzag` — smooth, nearly linear — and shrinks or reverses at Re=1e5, where bubble behaviour is threshold-like in geometry and trees are at home
3. **cm: a clearer MLP win than cl.** cm_ac is linear in camber with almost no α dependence
4. **cd: a toss-up.** The GBM's mid-Re drag result (§4.3) suggests trees suit the drag bucket
5. **Error correlation between GBM and MLP on cl: above 0.7.** Both are limited by what CST-18 + α + Re does not determine, plus label noise. Below 0.4 would surprise me and would mean §4.2 is overstated
6. **Width will not matter from 256 up; weight decay will matter more than width**Carried to tomorrow

## 2026-09-21 Session B
### Decisions for Week 2
**1. One harness, model passed in.** `scripts/cv_harness.py` owns the split, the floor, the OOF schema and the assertions; a model is a function `fit_predict(train, val, test)`. "The same protocol" should mean the same lines of code, not a careful copy — copies drift. Proof it changed nothing: the GBM through the harness reproduces week 1's tree counts exactly and its MAEs to 1e-6 (GATE 1).

**2. Standardise inputs *and* targets; statistics from `train` only, per fold.** Not train+val, not the whole dataset. This is the third appearance of the same trap — outer split, validation carve-out, now the scaler. Week 1's §7 only said inputs. Targets matter as soon as one network predicts all three: by variance cl is roughly 0.36, log₁₀cd 0.09, cm 0.003 (my estimates from Session F's spreads — `df[TARGETS].var()` settles it), so an unscaled summed MSE is about 100:1 cl:cm and the "multi-output" network is a cl network with two decorative outputs. Predictions are inverse-transformed before they leave the model. The harness never sees a z-score, and no MAE in z-units is ever written down as a result.

**3. The v0 network is boring on purpose.** `[256, 256, 256]`, SiLU, ~138k parameters. AdamW, lr 1e-3, weight decay 1e-4, batch 1024, constant LR. MSE. Max 500 epochs, early stopping patience 30 on validation loss, best weights restored. No dropout, no normalisation layers, no schedule. Everything interesting is a Friday experiment measured against this.

**4. Joint three-output network first.** It is the natural design, a third of the cost, and one artefact to serve at M5. "Three independent networks" — the GBM's actual structure — is a Friday experiment against it, per week-1 §7.4.

**5. Loss = MSE on standardised targets, equal weights.** Same objective family as the GBM's L2, so a difference between models is not a difference between losses. Huber is a week-3 question, relevant only if `s9104`-type labels turn out to steer the fit.

**6. Whole dataset on the GPU. No `DataLoader`.** 295,653 × 23 float32 is 27 MB. A DataLoader would spend its time collating 1,024 rows in Python while the 5090 idles. `torch.randperm(n, device="cuda")` per epoch, then slice.

**7. Tune on validation only — enforced, not promised.** The sweep script drops fold 0 on its first line and never computes a test metric; it cannot leak what it never loads. Fold 0's test airfoils get looked at once, by the chosen config, through the harness. Budget: **30 runs**, recorded. Known impurity, stated in the write-up: hyperparameters are chosen non-nested (fold 0's train+val contains airfoils that are test in folds 1–4). At 30 configs over 3 knobs the bias is far below the noise bar; nested CV would cost 5× for nothing visible.

**8. The noise bar: measure seed SD before interpreting anything.** Bar on cl = **max(0.003, 2 × seed SD)**, written down Thursday before Friday's numbers exist. A refinement to the line I wrote in week-1 §3.1: the 0.0027 behind "±0.003" is the fold-to-fold SD of the *level* — how much one fold's MAE moves with which airfoils are in it. GBM and MLP are scored on the same airfoils in each fold, so most of that cancels in the *difference*, and 0.003 is conservative for a paired comparison. Keep it — conservative is the right direction to be wrong — but always report the five per-fold paired differences beside it: five of five with the same sign is information even when each is small. What does *not* cancel is seed noise, which the GBM never had.

**9. Predictions before numbers.** Yours and mine, in `NOTES.md`, before Wednesday's first run. Mine are at the bottom of this file. My week-1 record is 0 for 2.

**10. Out of scope, written down so they stop nagging:** residual blocks, Fourier features, attention, physics-informed losses; seed ensembling (week 3, optional — it is a different model, not a tuned one); engineered thickness/camber features; de-duplication; the convergence classifier; MLflow/W&B (M4 — a CSV per sweep is the tracker this week); `torch.compile` (Python 3.14, not worth an evening).


M3 week 2, brought forward from Tuesday. `scripts/train_mlp.py`. Gate passed. No network yet.

### The gate

`build_mlp([])` is a bare `Linear(20, 3)` — no activation anywhere, so the model IS linear regression and `np.linalg.lstsq` gives its exact answer. Both go through the same standardiser, the same inverse transform and the same `metrics()` the floor and the GBM were scored by in week 1.

```
fold 0   train 188,631 / 1030 airfoils   val 47,546   test 59,476   device cuda
standardiser ok   val mean offset 0.3605
63 parameters
50.0s for 300 epochs (167 ms/epoch)

model                   lstsq     torch     ratio
cl                   0.123429  0.123433  1.000033
log10_cd             0.142341  0.142338  0.999977
cd (original units)  0.007560  0.007560  0.999976
cm                   0.015034  0.015034  1.000004

worst ratio off 1 by 0.0033%     GATE PASSED
```

The whole pipeline — standardisation, tensors on device, randperm batching, AdamW loop, inverse transform, scorer — reproduces a known answer. Same shape as week 1's Session B, where CST parameters through NeuralFoil had to give CL = 0.5580 before anything downstream was trusted.

**Two gate settings deliberately differ from v0**, both because the target is the least-squares optimum _exactly_:

- `weight_decay=0` — decay moves the optimum away from lstsq, so a correct pipeline would fail the comparison for a legitimate reason.
- `cosine=True` — at constant lr Adam orbits the optimum instead of landing on it. Measured on synthetic data, same seed and epochs: **1.3% off lstsq with the schedule off, 0.004% with it on.** The gate asks whether the PATH is right, so the last 1% of convergence has to be out of the way or it masks a real bug. v0 keeps a constant LR (decision 3); schedules are a Friday Round 3 question.

### 167 ms/epoch — the number to keep

185 batches of a 63-parameter model. Essentially all of that is Python launching kernels; the arithmetic is microseconds. So:

- v0 at ~138k parameters will cost roughly the same per epoch, because launches dominate, not matmuls. Budget ~90 s/fold, ~45 min for a 30-run sweep. The checklist's Friday estimate holds.
- If Friday feels slow, **batch size is the lever, not width.** The GPU is idle between launches at this scale.

### Finding: the linear model is WORSE than the no-geometry floor on cd

Fold 0 test rows only, against week 1's 5-fold numbers, so ±5%:

||cl|cd|cm|
|---|---|---|---|
|Floor (per-(Re,α) mean, no geometry)|0.1953|0.00606|0.04147|
|Linear, 20 features|0.1234|**0.00756**|0.01503|
|GBM|0.0615|0.00330|0.01082|
|NeuralFoil|0.0337|0.00244|0.00516|

Not a bug. A model linear in α cannot represent a drag bucket: cd(α) is a parabola and a straight line can only cut through it. The floor reproduces that shape exactly by construction while knowing nothing about the airfoil. **On cd, α-shape beats geometry.**

The other two rows follow the same argument. cl is nearly linear in α through the working range, so linear does well and beats the floor. cm is nearly FLAT in α and set mostly by camber, which is linear in the CST weights — hence 0.0150 against the GBM's 0.0108, only 39% worse, from 63 parameters.

Two consequences:

1. **Session F's baseline design is now justified by measurement.** It must be floor PLUS a linear geometry shift, not plain linear regression, because plain linear is strictly worse than the floor on cd. Tonight's 0.1234 is NOT that baseline and must not be quoted as it.
2. **Early support for prediction 3** (cm shows a clearer MLP win than cl). If 63 linear parameters land within 39% of a boosted-tree ensemble on cm, that surface is close to linear in these inputs — the regime where a network is at home and axis-aligned splits are not.

### Standardizer

Mine, per the contract in the docstring. Fitted on `train` only, float64 in for the moments and float32 out for the tensors. Round-trip on the targets is tight: max error 1.9e-7 on cl, 1.1e-8 on cm.

Gap found on review and fixed: `x_std > 0` was asserted but `y_std` was not. A constant target column then passes `fit` silently and `transform_targets` returns a column of NaN, which surfaces as a nan loss hundreds of lines from the cause. No target is constant in this dataset, so it would never have fired here.

Worth recording about check 3 (`val` does not standardise to exactly zero mean): it catches fitting on `val` itself and nothing else. Fitting on train+val or on the whole dataset moves the largest val column offset from ~0.55 to ~0.43 — smaller, nowhere near zero, and indistinguishable from nothing. **That leak is invisible to any assertion.** The only defence is that `fit` is called on `train` and on no other frame.

### Note

That was an expensive linear regression: 50 s on a 5090 for something lstsq solves exactly in ~80 ms, and the exact answer was already being computed four lines below to check it. Correct trade. The point was never the regression — it was establishing that the plumbing is right _while the right answer is still independently known_. On Wednesday, with 256-wide layers, a 3% gap could be a bug or an unconverged network and there would be no way to tell which.

### Carried to tomorrow

- Session C: v0 network, training loop, early stopping with best-weights restore — all by hand, for the torch practice. The restore is the one with the real trap: `state_dict()` returns live references, so a saved dict keeps training with the model and "restoring" it restores the last epoch.
## 2026-09-22 First neural network
### My predictions, before the run
Rationale: same inputs, same ~1,000 geometries -> data-limited, not model-limited. 
1. cl: MLP mirrors GBM. mlp/gbm between 0.95 and 1.05. 
2. cm: MLP better. mlp/gbm below 0.90. 
3. cd: about the same. mlp/gbm between 0.90 and 1.10. 
4. cl by Re: the mlp/gbm ratio is roughly flat across the five Re.

M3 week 2, a day ahead of plan. `scripts/train_mlp.py` (my `train_early_stopping` in Claude's scaffold), `scripts/tail_diagnostics.py` new. v0, fold 0, seed 42. **One decision left open on purpose — see the end. It comes first tomorrow.**

### The trainer

`train_early_stopping` is mine: AdamW, randperm batching, validation every epoch, patience counter, best-weights restore with `copy.deepcopy(model.state_dict())`. Three bugs found on review, all leftovers from merging `train_plain` into it: a stray `history.append(total / n_tr)` that made history alternate float/dict (DataFrame came out with none of the columns); 0-based epochs (checker wants 1, 2, 3, ...); `best_state` never initialised, so the divergence assert could never print its message.

Two checks live OUTSIDE my function, in the caller, and both were tested by planting the bug:

- restore check: re-evaluate val loss after return, assert it equals the best logged. Planted `state_dict()` without deepcopy -> fails with "It matches the LAST epoch: state_dict() was saved by reference."
- length check: run must be exactly best_epoch + patience long. Planted an off-by-one in the counter -> fails naming 127 expected, 126 got.

Order that matters: record the epoch's row, THEN test the counter and break.

### Overfit check — PASSED, 143x

10 airfoils, 1,758 rows, v0, wd 0, batch 128, cosine, 300 epochs. 0.6546 -> 4.57e-3. Per target, z-units: cl 1.74e-3, log10_cd 8.17e-3, cm 3.78e-3.

Threshold is 30x, MEASURED rather than guessed (the checklist said 100x; that sat on the edge). Synthetic data, same schema: linear 12x; 3 x Linear(256) with no activations 3x, landing on exactly linear's per-target losses because stacked Linears collapse to one map; v0 93-99x.

log10_cd lagged, not cl as Claude's docstring guessed. Plausible, unverified: laminar-bucket corners are near-kinks in cd(alpha) and MLPs learn sharp structure slowly; e678 and s1012 are low-Re sections.

### Predictions, stated before the run

Mine (thresholds as proposed by Claude, not edited): data-limited not model-limited, so the MLP mirrors the GBM.

||Me|Claude|
|---|---|---|
|cl overall|mirror, mlp/gbm 0.95-1.05 — **miss** (0.64)|MLP wins, 0.045-0.055 — direction right, magnitude beyond range|
|cm|better, < 0.90 — **hit** (0.50)|clearer win than cl — **hit**|
|cd|same, 0.90-1.10 — **miss** (0.74)|toss-up — **miss**|
|cl by Re|flat ratio — **half**: flat from 3e5 up, not at 1e5|margin smallest at 1e5 — **backwards**|

Claude's #5 (GBM-MLP error correlation > 0.7) and #6 (width flat, wd matters) are open until Friday.

### v0, fold 0

```
137,731 parameters   best epoch 61 of 91   21 s, 226 ms/epoch   restore ok

MAE          floor      gbm        mlp       mlp/gbm
cl           0.1878     0.06128    0.03916   0.64
cd           0.00590    0.00330    0.00243   0.74
cm           0.0398     0.01092    0.00541   0.50
log10_cd     0.0981     0.0549     0.0425    0.77

cl by Re     1e5     3e5     1e6     3e6     1e7
mlp/gbm      0.578   0.643   0.682   0.684   0.664
gbm          0.1008  0.0588  0.0521  0.0499  0.0468

lift slope   1e5: truth 0.1216  gbm 0.1245  mlp 0.1236   (passes: not 0.110)
```

cl difference 0.022 against a bar of 0.003. Leak paths walked before believing it: scaler fitted on train only; early stopping on val airfoils disjoint from train; test untouched until prediction; GBM matched row for row from week 1. Nothing. One fold, one seed — but 36% will not flip on seed noise.

The MLP's margin is WIDEST at 1e5, because that is where the GBM is weakest (0.101, 1.7x its 3e5 error). "Trees handle threshold-like bubble behaviour" was wrong here.

My "data-limited" rationale got an informative answer: changing only the model removed a third of the cl error, so the GBM was not at the data's limit. **Week-1 summary §4.2 ("signal the inputs do not determine") is weaker** — write-up item.

Runtime: early stopping ends around epoch 90, so ~20 s a run. Friday's 30-run sweep is ~15 min, not the 45 budgeted.

### The curves

Train smooth, still falling at 91. Validation jumps 2-3x between consecutive epochs (0.064 at 60, 0.134 at 70, 0.358 at 90); val/train 7.6x at the best epoch; val MSE ABOVE 1 at epochs 1-3, i.e. worse than predicting the mean. Per-target minima {cl 22, log10_cd 38, cm 69} — mostly noise at this level, NOT evidence on decision 4. An early reading that cm was being crowded out of the shared layers is retracted: see b707b below.

### Tails (tail_diagnostics.py)

Hypothesis going in: excellent on typical rows, catastrophic on a few, because SiLU extrapolates without bound and trees cannot.

**On test, mostly wrong.** The MLP beats the GBM at p99 on all three targets (cl 0.273 vs 0.354, cd 0.030 vs 0.040, cm 0.039 vs 0.057). Max errors about equal (both have a cl row off by ~1.0). Its larger RMSE/MAE (cl 1.76 vs 1.56) comes from a much better BULK, not worse worst rows. Distance from the training distribution hurts both almost equally (rank corr with max|z|: gbm +0.59, mlp +0.63). The MLP/GBM ratio is flat ~0.55-0.67 up to 6 sigma and flips to 1.19 only beyond 6 sigma — 7 airfoils. Test has nothing past 11 sigma.

**On validation, one airfoil.** `b707b` carries **43%** of val squared error at max|z| **128** (fold-0 train mean/std). Then goe802b 15 sigma, 7%; s9104 10 sigma, 3%. Top 5 of 258 carry 56%. So the validation curve was mostly b707b's curve, and epoch 61 was largely the epoch where one airfoil landed least badly.

s9104 again — week 1 blamed nonphysical XFOIL labels; it is also geometrically extreme. Week-3 thread.

### b707b: an ill-conditioned CST fit

Upper weights u5..u7 = +11.5, -22.1, +36.3 against n0012's 0.13-0.17; l6, l7 = -3.1, +9.4. Alternating, growing toward the TE — and fit_max_dy 0.0011. The coefficients cancel almost exactly: the SHAPE reconstructs fine, the REPRESENTATION is absurd, and the representation is what the model sees. Fitted te_thickness is 0.000; hypothesis, unverified: a real TE gap pinned to zero, with the aft weights absorbing it. Plotting the file would settle it.

Census, largest raw surface weight per airfoil (no scaling statistics): median 0.39, 99th pct 1.54, max 36.3. Eight airfoils above 2, one above 10. Rare, not corpus-wide. Sign flips per surface: n0012 0; nearly every top-15 airfoil 4-7.

```
                band        dead  test  train  val
                (2, 5]       0     2     2      2
                (5, 10]      0     0     1      0     <- b707c, 8.9, TRAIN
                (10, inf)    0     0     0      1     <- b707b, 36.3, val
```

What it connects to:

- `b707c` (train, 8.9, 7/7 flips, te_thickness 0.000): same family, same pathology — likely the files.
- Göttingen: 6 of the top 15 (goe481, goe802a/b, goe440, goe462, goe388), fit_max_dy ~0.01. Old coarse digitisations; an unregularised least-squares fit chasing their noise. goe451 (dead) was week 1's 2nd-worst fit.
- The three test airfoils where the MLP lost — naca23024, goe462, goe802a, the three most distant (10.6-11.3 sigma) — are all in the top 15. The MLP's far-tail weakness IS oscillating coefficients.
- **3 of the 16 dead airfoils are in the top 15** (fx3, kenmar, marsden); base rate predicts 0.15. Strong support for week 1's untested "surface quality, not aerodynamics" on the dead set.
- kenmar and marsden: near-identical fingerprints (1.7571 / 1.7553, same flips, same fit_max_dy). Possibly one geometry in two files — near-duplicate thread.

**Lesson for the data card: fit_max_dy measures reconstruction, not representation.** Week 1's geometry screen only looked at the residual and could not see this. Sign flips per surface is the screen that can.

Claude's first census used median/MAD robust z and flagged 540 airfoils — meaningless. te_thickness is zero-inflated, its MAD tiny, so any real TE gap scored hundreds of "sigma"; the guard only caught MAD exactly 0. Those "outliers" (s9104BTE, fx77w270, mi-vawt1, arad*, hs*) are genuinely blunt trailing edges, not fit artefacts.

### DECIDE TOMORROW, before anything else

**Stopping metric for the five-fold run: val MSE (v0 as specified) or val MAE.** Under MSE, one airfoil at 36 picks the epoch; MAE cuts its pull from quadratic to linear, and MAE is what we report. Claude leans MAE. Constraints on HOW to decide: on principle, not by experiment — val cannot referee it (stopping on MAE wins on val MAE by construction), and fold 0's test has been seen once, so comparing the two rules there and keeping the winner would be choosing with test.

### Parking lot additions

- Regularised CST refit (penalise coefficient roughness) — v2 dataset, both models rerun. Week 3 earliest, likely M4.
- Model-side alternatives, only if the refit waits: clip standardised inputs; median/IQR scaling so b707c stops stretching u7's training spread.
- Plot b707b / b707c: is te_thickness pinned against a real gap?
- kenmar vs marsden: same geometry?
- Data card: sign-flip screen beside fit_max_dy.
- Checklist Round 3 needs rewriting: cosine and early stopping want the same job (cosine needs a known end; at T_max=500 and a stop near epoch 100 the LR is still ~90% of its start). Honest versions: cosine over a FIXED budget with early stopping only choosing the restore epoch, or ReduceLROnPlateau (`sched.step(val_loss)`, patience shorter than early stopping's).
## 2026-09-23 Session D, part 1 — Stopping rule; seed study; THE BAR

M3 week 2, evening, a day ahead of plan. Closes the decision Session C left open.

> ### THE BAR: **0.003** on cl test MAE
> 
> **Seed SD of cl test MAE = 0.00132** (5 seeds, fold 0, v0, stopping on val MAE) 2 x SD = 0.00264, so the floor holds: **bar = max(0.003, 2 x SD) = 0.003.**
> 
> Written down BEFORE any five-fold MLP result exists (decision 8).
> 
> Relative seed SD is ~3% on every quantity: cl 3.3%, cd 3.5%, cm 3.0%, val MAE 3.0%. For scale, week 1's GBM fold-to-fold SD on cl was 0.0027 — twice this. As decision 8 anticipated, 0.003 is conservative for a paired comparison on identical airfoils; keep it, conservative is the right direction to be wrong.
> 
> **Against the GBM on the same rows: gap 0.021 = 7.0 bars.** The worst seed alone (0.0423) beats the GBM by 6.3 bars. The MLP win is not seed luck.

### Decision: early stopping watches val MAE

`STOP_METRIC = "val_mae"`, from here on — seed study, five-fold run, Friday's sweep.

Why: under val MSE one airfoil (b707b, 128 sigma, ill-conditioned CST fit) was 43% of the stopping criterion. MAE gives every row linear pull instead of quadratic, and it is the metric we report. Same move as in CFD: don't declare convergence off a global residual that one unimportant corner of the mesh dominates — watch the quantities you will report.

Scope: STOPPING only. The training loss stays MSE (decision 5). Down-weighting bad rows in training — Huber — is a different question (it changes what the model learns, not which epoch is kept) and stays parked. MAE excludes nothing: b707b still counts, linearly.

How it was decided: on principle, before any MAE-stopped result existed. Validation cannot referee it (stopping on MAE wins on val MAE by construction), and fold 0's test had been seen once, so running both rules and keeping the winner would have been choosing with test.

Code: `evaluate` now returns a flat dict of every metric (`val_loss`, `val_mae`, per-target MSE and MAE), so the trainer never needs editing when a metric is added. My trainer edit, three spots: `m = evaluate(...)`, track the best on `m[STOP_METRIC]`, `row = {..., **m, ...}` replacing the zip loop, log line reads `m[STOP_METRIC]`. Checker, restore check and plot all read `STOP_METRIC`. A half-done edit (dict taken, best still tracked on `val_loss`) is caught by the length check, which names the cause — tested by planting it. Outputs now tagged `_mae`, so the committed MSE-stopped fold-0 files stay as history.

### Seed 42 under MAE: identical to Session C

Both metrics have their minimum at epoch 61, so the same weights were restored and every test number matches Session C to every printed digit. On this seed the decision changed nothing.

The torch GPU path is **bit-reproducible** on this machine: same seed, same trajectory, same digits. LightGBM was not (Session A). So the seed study below measures genuine seed-to-seed variation, not run-to-run jitter.

Is epoch 61 good for everyone, or still b707b's epoch? Under MAE, 61 is a clear minimum (2.3% below the next-best epoch, 7.6% below its neighbours). But MAE reduces b707b's pull without removing it: back of the envelope, its 43% share of squared error at epoch 61 means errors of a couple of z-units on its rows, i.e. roughly 5-9% of val MAE — the same size as the dip. One run cannot separate the two.

Under MAE the curves look ordinary: val MAE improves 16% from epoch 20 to 61, then plateaus, while train MSE keeps falling 3.2x. Session C's MSE chaos was entirely the tail.

**Decision 4, first credible evidence.** Per-target val MAE, own best epoch vs the joint stop at 61: cl best at 22, +2.1% at 61; log10_cd best at 52, +3.3%; cm best at 69, +6.8%. Upper bounds (each curve's own argmin flatters it). So per-target stopping buys a few percent at most; E3 still tests whether independent networks gain from not SHARING LAYERS.

### Seed study — fold 0, v0, stopping on val MAE

```
seed   cl       cd       cm       stop  val_mae   mse_would_stop  val_mae_there
42     0.03916  0.00243  0.00541   61   0.10365        61           0.10365
0      0.03900  0.00264  0.00564   35   0.10567        23           0.10837
1      0.04050  0.00261  0.00586   27   0.10979        27           0.10979
2      0.04225  0.00267  0.00582   34   0.10798        34           0.10798
3      0.04067  0.00253  0.00569   31   0.11174        18           0.11438

mean   0.04032  0.00258  0.00568              0.10777
std    0.00132  0.00009  0.00017              0.00321
```

**Headline, restated with seed means — quote these from here on, not seed 42:**

||GBM|MLP, 5-seed mean|change|
|---|---|---|---|
|cl|0.0613|0.0403 +/- 0.0013|-34%|
|cd|0.00330|0.00258 +/- 0.00009|-22%|
|cm|0.01092|0.00568 +/- 0.00017|-48%|

Seed 42 happened to be best on cd and cm, so its single run overstated those two (-26%, -50%). Not cherry-picked: 42 was fixed before anything ran.

Claude expected large seed variance from Session C's jittery MSE curves. Wrong: 3.3% on cl. The noisy MSE curve misled about that too.

**Stopping epochs fit the per-target picture.** Seed 42 ran to 61; the other four stopped at 27-35. Seed 42 is best on cd and cm, whose own val optima sit late (52, 69); seed 0, stopping at 35, is best on cl by a hair, whose optimum sits early (22). Five points, thin — but the same story as the per-target curves: cl wants to stop early, cm late, the joint network compromises. More reason for E3, and for Round 3's plateau scheduler: lower LR damps the jitter that lets a run stop on an early, noisy minimum.

**MSE vs MAE stopping disagreed in 2 of 5 seeds**, and both times MSE would have stopped EARLIER (23 vs 35, 18 vs 31). The +2.5% val-MAE cost in those two is an upper bound, not a result — MAE wins on val MAE by construction. The informative part is that MSE's minimum came early: a tail airfoil having a lucky epoch before the bulk has finished learning.

**For Friday's sweep:** val MAE seed SD is 0.0032 (3%). With one seed per config, differences under ~6% are noise. Either rerun the top 2-3 configs with a couple of seeds each, or only believe differences larger than that.

### MLP into the harness

`fit_predict_mlp(train, val, test, seed=SEED)` in train_mlp.py, returning original-unit predictions and the training history as the diag frame. Registered in run_cv.py behind a lazy import, so GBM runs never load torch. Reads MLP_PARAMS directly: no override path through the harness, so every five-fold number corresponds to MLP_PARAMS as committed. **Gate: harness fold 0 == run_fold seed 42, max |diff| 0.00e+00 on all three targets.** The torch path is bit-reproducible, so "within seed SD" became "exact".

### Five-fold MLP on v1

```
                mae_all   (GBM)     mae_unflagged (GBM)     median  p99    max
cl              0.0429    0.0615    0.0395   0.0610         0.0225  0.293  6.74 (GBM 1.29)
cm              0.0060    0.0108    0.0054   0.0107
log10_cd        0.0473    0.0540    0.0409   0.0535
cd (orig)       4.85e7    0.0033    0.00237  0.00326                       5.5e11 (GBM 0.216)

cl per-fold paired diff MLP - GBM (bar 0.003):
  all rows   -0.0221  -0.0207  -0.0070  -0.0237  -0.0197
  unflagged  -0.0224  -0.0207  -0.0202  -0.0237  -0.0201
```

The MLP beats the GBM in every fold beyond the bar, with or without the flagged set, and at the median and p99 on every target. It loses only in the max column, and the max is one airfoil.

**cd in original units = 4.85e7.** Summed |cd error| 1.4e13: at least one row predicts log10 cd ~ 13. `b707b`, cl MAE 6.09, sits in fold 2's TEST set.

**Fold 2 trained the cleanest and failed the worst.** Best val MAE of the five (0.090), val MSE never above 0.07, no spikes — because b707b is in its test set, not its validation set. **A clean validation curve says nothing about a geometry outside what validation contains.** It also corrects Tuesday's reading: the "catastrophic on a few rows" hypothesis was right; fold 0 couldn't show it because b707b sat in fold 0's validation.

paired_check.py (new): the flagged set is Tuesday's census rule, max |surface weight| > 2, geometry-only, applied to both models: 8 airfoils, 1,079 rows, **5 of 8 in fold 2's test set** — fold 2 is the extrapolation fold. The MLP is worse than the GBM on all 8. Two are physically absurd, in opposite directions:

- b707b: largest predicted cd anywhere on its polars 5.5e11 (true 0.164)
- b707c: largest predicted cd anywhere 0.00077 (true 0.0805) — below flat-plate skin friction, at stall, every Re. Invisible in the MAE: its errors are bounded by the true drag. Only a max column shows it.

### What the model was actually given — cst_shape_check.py (new)

Reconstructing b707b from its own 18 coefficients: an ordinary section to ~60% chord, then both surfaces rear up to **y = 1.054 at x = 0.93** (t_max 0.74, 5 extrema on the upper surface).

**CORRECTION to Tuesday's notes.** "The SHAPE reconstructs fine, the REPRESENTATION is absurd" was wrong for the 707s. The shape itself is invented. fit_max_dy = 0.0011 only because fit_residual measures at the file's own points.

Overlays against the raw files:

- b707b: 31 points, **nothing between 0.60 and the TE** on either surface (gap 0.40)
- b707c: 33 points, nothing between 0.70 and the TE (0.30). Fit: upper dives to -0.22, lower rises to +0.08, **the surfaces cross at 78% chord.**
- goe440: fit passes through every point, sane highly cambered section — large sign-flipping coefficients over a sane shape: the points-as-features case.
- goe802b: the FILE has a sharp lower-surface bump near 10% chord; the fit only half-follows it. A data question, not a fit question.
- s9104: a clean, genuinely extreme shape — its 10 sigma is real geometry.

Shape census, all 1,628: t_max median 0.119, 99.9th pct 0.289; only b707b above 0.30. Surfaces crossing: b707c (-0.297), plus four thin sections touching by < 0.2% chord (m9, e378, as6096, mh150 — dead). **Exactly two shapes the model saw are not airfoils, and they are the MLP's two absurd predictions.**

For the data card: fit_max_dy measures reconstruction AT the file's points, not the shape between them.

### Decision: step back and build v2

Not "proceed and disclose". Reasoning: for b707b/c neither the features (CST invention) nor the labels (XFOIL's spline across the same gap) describe the real Boeing section.

Where the rule lives (my correction to Claude's first proposal of qc_polars, then audit + build_dataset): **build_manifest.py is where M2 decides what stays.** Its charter — every criterion geometric and a priori, computable before XFOIL — fits exactly. Precedent: THICKNESS_MAX came from fx79w660a's fiction the same way: a failure revealed a geometric screen, applied to the whole corpus. Measurement in audit_uiuc.py; threshold in build_manifest.py; loader (build_dataset) holds standing checks.

Built and tested (by Claude, against my uploaded files):

- **versions.py:** DATA_VERSION in one place. Inputs keep `_v1` (polars, QC, geometry, shape check, folds, NeuralFoil); dataset-keyed outputs derive from it (`m3_dataset_<v>`, `results/m3_*_<v>.*`, figures under `results/figs/<v>/` for v2+). Seven scripts: paths only.
- **build_dataset.py:** airfoils from the version's manifest; MANIFEST_AIRFOILS per version (v2 unset until the manifest exists); dead set = DEAD_AIRFOILS ∩ manifest; **NOT_AIRFOILS = {v1: {b707b, b707c}, v2: {}}** from the shape census (t_max > 0.5 or surfaces crossing by > 0.01).
- **audit_uiuc.py:** largest chord-wise gap between consecutive points per surface, and where it starts. Measurement only.
- **build_manifest.py:** `sparse_coverage` criterion (threshold unset); `--tag` versions the included/excluded CSVs; refuses to overwrite a manifest; `--parent` asserts a new manifest is a strict subset of its parent and that everything dropped carries the new flag.
- Sandbox tests: v1 pipeline 17 output files identical in name and content; build_dataset v1 identical row-for-row; v2 = v1 minus exactly the screened airfoils; every refusal fires naming its cause.

Found while testing: **the existing multi-element screen already catches gaps — but only in dense files.** `_count_elements` breaks at 10x the file's own median spacing, so a gap in a 0.01-spaced file reads as a second element, while the 707s — sparse everywhere — pass. The new screen is absolute; that's why it's needed.

**Gates on real data, all green:**

- A: `build_dataset --check` — v1 295,653 rows, 1,612 airfoils (1,628 - 16); non-airfoil set exactly {b707b, b707c}
- B: MLP fold 0 through every changed import — three zeros
- C: analyze_cv writes to the same paths — only the commit line changed

Commits: today's work first, as it ran (MAE stopping + harness; the two new scripts; results + notes), then the refactor in two (paths; v2 machinery).

### The gap distribution, and the rule it turned out to need

Audit rerun. 1,628 v1 airfoils: max_gap median 0.054, 99th pct 0.113, max 0.401. Tail:

```
0.16-0.22   b737b 0.162  b737a 0.186  goe711 0.200  n8h12 0.202
            du861372 0.205  b737c 0.217            -> overlays: all CLEAN
0.30-0.40   b707c 0.300  e49 0.338  b707b 0.401
```

(AeroSandbox's copy of UIUC, used as a preview: max 0.162, lacks b707b/c.) The Boeing sections — 707 and 737 — are all sparse aft.

e49: 24 points, three large gaps (lower 1%-33% and 45%-79%, upper 38%-62%); the fit spans them smoothly and plausibly. The shape census never flagged it. It was also the MLP's #2 worst fold-0 test airfoil — corroboration only; the cut must rest on geometry, not on which airfoils the MLP failed.

Claude's recommended cut moved 0.20 -> 0.25 (goe711 sits at exactly 0.200; the 0.16-0.22 cluster is verified clean). Then superseded by this:

**My observation: the 707 gaps run from the last point all the way to the TE; every other file has points near the TE.** The mechanism: CST's class function x^0.5 (1-x) is ZERO at the TE, so the TE point is satisfied whatever the weights — it carries no shape information. A gap ending at the TE is therefore polynomial EXTRAPOLATION past the last real point; an interior gap is interpolation. Tested by planting the same gap sizes both ways on complete files (largest fit-vs-true distance inside the gap, fraction of chord):

```
gap            0.10     0.15         0.20         0.30         0.40
interior      <=0.004  <=0.003      <=0.003      0.004-0.015  0.017-0.068
terminal      <=0.005  0.003-0.010  0.008-0.019  0.036-0.137  0.16-1.08
```

**b707a with a terminal 0.40 gap invents a hump of 1.075; the real b707b's is 1.054.** Same family, same gap, same hump. Terminal gaps are ~10x worse at every size and depart from noise already at 0.15. Claude's earlier explanation ("the real file is also sparse forward") is retracted — its first dose-response kept points at x >= 0.99, so every gap it planted was interior.

Consequence: one max_gap cut conflates two mechanisms an order of magnitude apart, and can get them backwards (a 0.20 terminal gap would pass a 0.25 cut while e49's 0.34 interior gap would not). **Two measurements, two cuts:** terminal gap (cut near 0.15) and interior gap (cut near 0.30), each set on its own distribution. e49 gets decided by the interior cut.

GAP_MAX NOT set; step 3 NOT run.

### Carried to tomorrow

1. Claude: split the audit measurement into terminal and interior gap per surface — terminal robust to files with two points stacked at the TE — and the second criterion in build_manifest.
2. Rerun the audit; check old columns unchanged (the step-1 gate was not recorded tonight — rerun it, seconds).
3. Both distributions; set both cuts; dose-response + distributions beside the constants; EXPECT lists.
4. Runbook steps 3-6: v2 manifest, dataset (MANIFEST_AIRFOILS['v2']), predictions BEFORE the runs, GBM then MLP, analyses, seed study on v2.
5. Friday: sweep on v2. Round 3 needs rewriting first (cosine vs early stopping conflict — ReduceLROnPlateau, or cosine on a fixed budget).

### For the write-up and data card

- fit_max_dy is blind between points; gap screens (terminal, interior) and the shape census close it.
- The multi-element screen's relative threshold misses uniformly sparse files.
- Week-1 summary §4.2 ("signal the inputs do not determine") weakened: changing only the model removed a third of the cl error.
- Softening of the determinism claim (Session A) still pending.
- v1 stays committed as the record; v2 numbers reported beside it.

## 2026-09-24 Session E — v2: screens, card, dataset, both models 

M3 week 2. Planned as a light session, turned into the full v2 build. Everything below is committed.

### Point coverage: two screens, not one

My observation Wednesday night — the 707 gaps are the only ones that run to the trailing edge — became the rule. CST's class function x^0.5 (1-x) is zero at the TE, so the TE point carries no shape information: a terminal gap is polynomial extrapolation, an interior gap is interpolation.

```
gap            0.10     0.15         0.20         0.30         0.40
interior      <=0.004  <=0.003      <=0.003      0.004-0.015  0.017-0.068
terminal      <=0.005  0.003-0.010  0.008-0.019  0.036-0.137  0.16-1.08
```

(largest fit-vs-true distance inside a planted gap, fraction of chord; b707a with a terminal 0.40 gap: 1.075 — the real b707b's hump is 1.054)

audit_uiuc.py: seven new columns — term_gap, int_gap, le_gap (+ per surface). Terminal gap ignores points within 0.1% chord of either end, so a file with two points stacked at the TE still reports its real gap (tested: planted stacked-TE file reads 0.40, not 0). **Gate: all 35 existing audit columns identical** to Wednesday's audit. (/tmp/audit_before.csv, the pre-gap backup, did not survive the night; build_manifest's subset check covers that unrecorded gate instead — any change in an older column would change what an older screen accepts.)

Distributions, 1,628 v1 airfoils:

- **term_gap:** 99th pct 0.100 — the files whose last point is at 90% chord, largest 0.101 — then NOTHING until b707c 0.300, b707b 0.401.
- **int_gap:** 99th pct 0.111; b737b .162, b737a .186, goe711 .200, n8h12 .202, du861372 .205, b737c .217 (all six overlays clean); nothing until e49 .338.
- **le_gap:** max 0.026 (clarkk). Dense at the LE everywhere; recorded, no screen.

**TERM_GAP_MAX = 0.15, INT_GAP_MAX = 0.25**, each mid-band in an empty stretch of its own distribution and consistent with its dose-response. (0.20 on a single max_gap would have split the clean cluster, and goe711 sits at exactly 0.200.)

**v2 manifest:** 1,628 -> 1,625. Dropped b707b, b707c (sparse_te), e49 (sparse_interior). Subset check passed: every older screen accepts and rejects exactly what it did in v1. 1,665 files -> 40 excluded.

no_thickness fires on naca1 and has since M2 (card §5); build_manifest's "EXPECT 0" docstring was stale -> EXPECT 1.

### Data card v2 — docs/DATA_CARD_v2.md

Per v1's own §9: a manifest change means a new version with its own card, v1 frozen. v2's card copies every unchanged section verbatim from v1; rewritten: summary, files ("none of its own"), §4.1 derivation (no XFOIL run), §5.1 point coverage, §6, §7.3-7.4, §7.9-7.10, §8, §9.

**scripts/card_stats.py** computes every number in §6-7 for any manifest, and checks v1's published card against v1's own files first:

- §6 reproduces exactly (1e7 mean sweep conv 90.75 vs 90.8: rounding). Truncated peak reproduces with either denominator.
- **§7.3-7.4 do NOT reproduce** — zigzag medians (0.253 ... 0.030 published, 0.210 ... 0.020 from the files), 1e5 slope 0.1250 vs 0.1209, R^2 0.963 vs 0.984, 357 / 1-of-1,554 vs 361 / 2-of-1,596 — under any sweep filter tried (n_converged >= 1, 3, 5, 10, 20; slope_n_fit >= 5, 10). Most likely an earlier QC run during development. Every qualitative claim holds. v2 card reports the recomputed values and says so (§7.10).
- **§8's 0.148 DOES reproduce**: 1e7 cl_zigzag p99 = 0.1478 (v2 0.1479). Claude had written that it didn't, before the number existed — caught by the script, corrected before commit. analyze_cv.py's ZIGZAG_THRESHOLD stands.

v2 numbers: 333,125 rows, 295,326 converged (88.65%); hangs 343 of 8,125; 267 airfoils hang at least once; retry 8,035 of 14,912. The three removed airfoils converged on 327 of their 615 rows (53%) — XFOIL struggled too.

v1 card erratum: [x] added (moved under the title in week 3).

### Dataset v2

```
data v2: 295,326 rows  1609 airfoils (1625 manifest - 16 dead)
per fold: [59407, 59135, 59419, 58530, 58835]
```

Folds 1, 3, 4 identical to v1; fold 0 -69 (e49, 69 of 205 rows converged), fold 2 -258 (b707b, b707c); total 327 as the card predicted. Non-airfoil check passes with the empty set. cold_retry rows 8,035 = the card's retries recovered.

### Predictions, then v2 results

**Caveat found before running:** split_train_val permutes each fold's airfoil list with seed 42 — remove three airfoils and the list length changes, so **every fold's validation set is redrawn**. v1 -> v2 deltas therefore mix the removal, a new val draw (~seed-sized for the MLP) and the GBM's run-to-run jitter. MLP-vs-GBM WITHIN v2 stays fully paired. For M4: assign val membership by a fixed per-airfoil hash, so dataset edits stop reshuffling it.

||v2|mine|Claude|
|---|---|---|---|
|GBM cl vs 0.0615|0.0606|barely moves ✓|0.061 ± 0.001 ✓|
|MLP cl vs 0.0429|**0.0400**|about the same ✗|~0.040 ✓ (b707b alone was ~0.003)|
|MLP cd, orig units|**0.00250** (was 4.85e7)|large reduction ✓|0.0024-0.0026 ✓; max below 1 ✗|
|fold 2 worst?|tie, folds 1 and 2 at 0.0408|no — draw|fold 1 worst — draw|
|MLP loses on the 6 flagged|5 of 6|all 6 ✗|most ✓, but called goe440 the clearest loss ✗|

```
                mae_all          median           p99              max
                gbm     mlp      gbm     mlp      gbm     mlp      gbm     mlp
cl              0.0606  0.0400   0.0368  0.0221   0.362   0.277    1.15    2.04
cd (orig)       0.00330 0.00250  0.00096 0.00071  0.0405  0.0298   0.179   1.05
cm              0.0106  0.00537  0.0069  0.0029   0.055   0.036    0.26    0.46
log10_cd        0.0535  0.0420   0.0352  0.0245   0.312   0.293    0.84    1.17

cl per fold     mlp  0.0404 0.0408 0.0408 0.0402 0.0377
                gbm  0.0619 0.0638 0.0603 0.0615 0.0553
paired MLP-GBM      -0.0215 -0.0230 -0.0195 -0.0213 -0.0176   (bar 0.003)
```

**MLP better by 34% cl, 24% cd, 49% cm, 22% log10_cd**, at the median and p99 on every target, 6-8 bars in every fold. mae_all 0.0400 vs mae_unflagged 0.0396: the remaining flagged airfoils barely touch the aggregate. **The max column is still MLP-worse on every target.**

**goe440 flipped** 0.735 (v1) -> 0.106 (v2), now beating the GBM (0.260), with its geometry unchanged and the 707s never in its training set (all fold 2). What changed: the redrawn validation split and e49 leaving training. **The MLP's predictions on out-of-distribution airfoils are about as unstable as they are wrong** — one run's number for one outlier is not a measurement.

### A second failure mode: goe531 at Re 1e5

The cd > 1 is one sweep: goe531, Re 1e5, alpha -5 ... 0.5. MLP cd 0.78-1.24 (true 0.15-0.18; GBM 0.05-0.16), cl -0.93 vs true -0.21. **Its geometry is ordinary by every screen** (t/c 13.7%, max|w| 0.98, gaps 0.05 / 0.10, no crossing). Not input-space extrapolation — a rare flow regime.

The polar (plot_anomalies): cd never below 0.135 anywhere, including alpha 1-9 where cl climbs cleanly 0 -> 0.68; no drag bucket (11 sign changes in dCD); slope 0.081, 28/41 converged, peak truncated. **Most likely an XFOIL separated-flow solution its BL method isn't valid for** — a label problem. Stays in the data (no exclusion on outcome). But the MLP predicted 1.24 where even this label says 0.18: an **output clamp** to the training range (cd max 0.252) would cut that error from 1.05 to ~0.07; input clipping would do nothing.

**cd_min across the QC file** (whole file, v1's airfoils included):

```
Re     median   p99     max
1e5    0.0174   0.0707  0.1349   goe531
3e5    0.0094   0.0241  0.0970   goe531
1e6    0.0062   0.0133  0.0651
3e6    0.0050   0.0095  0.0204
1e7    0.0050   0.0077  0.0182
```

Top ten all at 1e5 / 3e5; goe531 and l1003 appear at both; Göttingen recurs (goe531, goe561, goe571); eight of ten 9-19 of 41 converged. A continuous tail, no break — card §7.8 applies: a limitation and an optional consumer flag, not an exclusion.

### Carried

- Card v2: §7.11 "Drag floor at low Reynolds number" + §8 flag row — numbers through card_stats.py restricted to v2's airfoils, not the one-liner.
- Output clamp: decide on principle; measure on validation (sweep), not test.
- Seed study on v2; analyze_cv and compare_neuralfoil on v2.
- The sweep (week-2 gate item still open) and the one comparison table with NeuralFoil and error correlation (the other).
## 2026-09-25 Session F — Seed study v2, the sweep, the tuned MLP, the table 

M3 week 2. Closes the week-2 gate: the sweep (chosen on validation only, 30 of 30 runs recorded) and the one comparison table.

### Seed study on v2 (v0, fold 0)

```
seed   cl       cd       cm       stop  val_mae  max cd predicted
42     0.04043  0.00276  0.00586   32   0.10022  1.236  goe531
0      0.03926  0.00259  0.00557   41   0.09664  0.386  goe531
1      0.03983  0.00243  0.00534   49   0.09766  0.430  goe531
2      0.04136  0.00295  0.00603   23   0.10296  1.280  goe531
3      0.03911  0.00248  0.00552   35   0.09689  0.612  goe531
mean   0.04000  0.00264  0.00567        0.09888
std    0.00092  0.00021  0.00028        0.00269
```

- **BAR stays 0.003** (2 x SD = 0.0018; floor holds). MLP 7.3 bars better than the GBM on fold 0. Seed SD fell ~30% from v1 (0.00132) — plausibly because b707b no longer sits in fold 0's validation set pulling the stop around.
- **Sweep noise band: 5%** (val MAE seed SD 2.7% of its mean), replacing v1's ~6%.
- **goe531 is a stable failure with an unstable size**: every seed puts its largest cd there, 0.39-1.28, all above the training max (0.252).
- Hint that earlier stopping -> bigger blow-ups: NOT supported by the sweep (w64 trained 314 epochs and still reached 0.36; w1024 stopped at 19 at 0.14).

### The sweep — sweep_mlp.py, fold-0 train/val only

Never loads fold 0's test rows (drops them first, asserts). Selection on val_mae_z, the stopping metric. Idempotent; budget counted; the output clamp scored for free on every run (`*_c` columns: same model, clipped predictions). Round 3 rewritten before running: cosine vs early stopping is a conflict (cosine needs a known end), so the schedule tested was ReduceLROnPlateau (halve on a 10-epoch stall; hook added to my trainer as `plateau_patience`, default off).

**Cross-check:** the sweep's v0 run (w256, lr 1e-3, wd 1e-4, s42) scored 0.10022 — exactly seed 42's val MAE in the seed study. Same split, same trainer, bit for bit.

| round                           | finding (single seed unless said)                                                             |
| ------------------------------- | --------------------------------------------------------------------------------------------- |
| 1 capacity                      | best per width 0.0983 (64) -> 0.0951 (256) -> 0.0901 (1024); lr second-order                  |
| 1x edge                         | w2048 0.0882: 2.2% better, inside the band, 4x params -> **1024 on cost**                     |
| 2 decay (weight regularization) | 0 to 1e-3 identical at lr 1e-3; 1e-2 -1.7%; lr 3e-3 erratic + one blow-up (cd 0.56)           |
| 2x edge                         | wd 0.1: 0.9% better than 1e-2 -> by the pre-stated rule, Round 3 on 1e-2                      |
| 3 depth, schedule               | **depth 5 0.0813 (-8.2%)**; depth 2 0.1036 (+17%, cd 1.02); plateau -1.4% (noise) -> constant |
| replication                     | three configs x three seeds, table below                                                      |

```
config (w1024, lr 1e-3)      seeds  mean val_mae_z   sd
depth 5, wd 1e-2               3      0.0805        0.0011
depth 3, wd 0.1                3      0.0881        0.0016
depth 3, wd 1e-2               3      0.0894        0.0010
```

**Decision rule, stated before the replication:** a difference between two 3-seed means must exceed ~4.5% to count; otherwise the shallower network; at depth 3, a tie goes to wd 1e-2. **Depth 5 wins by 8.7-10%, and every depth-5 seed (0.079-0.081) is below every depth-3 seed (0.087-0.090).**

Exclusions decided before the numbers: w2048 (cost rule), lr 3e-3 (erratic, blow-up). Budget: exactly 30 of 30. **Depth > 5 unexplored** — the edge rule asked for it, the budget said no. Selection not nested (decision 7).

Claude's prediction 6 wrong on both halves: width mattered (to 1024), weight decay mattered less than width.

Across width AND depth, the smaller networks are the ones that extrapolate wildly (w64/w256 and depth 2 reached cd errors of 0.6-2.2; w1024+ and depth 5 stayed below 0.25 unclamped). Five-fold confirmed it for the tuned model (below).

### Freeze

```python
MLP_TUNED = dict(MLP_PARAMS, hidden=[1024] * 5, weight_decay=1e-2)   # ~4.2M params
```

**MLP_PARAMS stays v0 forever** — overwriting it (checklist E4 as written) would have made `--model mlp` silently mean a different network and overwritten the committed v0 results. run_cv registry: `mlp` (v0, never redefined), `mlp_tuned`, `mlp_tuned_clamp`. `fit_predict_mlp(..., params=None, clamp=False)`; the clamp clips each target to its range in THAT fold's training data. Tested: v0 through the edited code bit-identical to its committed predictions; clamped == raw wherever raw is in range, bounded everywhere.

The two tuned runs train identical networks (bit-reproducible), so the clamp's test effect is a paired measurement, reported after the decision.

**Shipped model:** [x] mlp_tuned (raw, no clamp; decision at the end of this entry)

### The table — compare_models.py, identical rows, data v2

```
                   cl       cd (orig)  cm       log10_cd  cl_max  cd_max
floor              0.1953   0.00606    0.0414   0.0996
gbm                0.0606   0.00330    0.0106   0.0535    1.15    0.179
mlp_v0             0.0400   0.00250    0.00537  0.0420    2.04    1.053
mlp_tuned          0.0337   0.00191    0.00449  0.0341    1.73    0.156
mlp_tuned_clamp    0.0337   0.00191    0.00447  0.0341    1.72    0.156
gbm+mlp /2         0.0409   0.00236    0.00656  0.0391    0.89    0.137
neuralfoil         0.0331   0.00190    0.00493  0.0335    1.22    0.154

cl per fold, tuned - gbm:  -0.0286  -0.0282  -0.0268  -0.0290  -0.0217   (7-10 bars)
```

- **Tuned vs v0:** cl -16%, cd -24%, cm -16%. **Tuned vs GBM: cl -44%.** (Asymmetric — the GBM was never tuned. v0 vs GBM is the like-for-like one.)
- **Tuned MLP ~ NeuralFoil:** cl within 2%, cd identical, cm 9% better — from ~1,000 training airfoils. NeuralFoil stays a reference, not a contest.
- **The clamp barely acts on test: tuning fixed most of the extrapolation itself.** goe531's largest cd: v0 1.236 -> tuned 0.261 -> clamped 0.252 (true 0.183). Every MAE equal or slightly lower with the clamp. It is now a pure safety guard for inputs not yet seen.
- **Where each wins:** tuned MLP beats NeuralFoil at 1e6 and 3e6, and post-stall by 28% (0.071 vs 0.100); NeuralFoil better at 1e5 and 3e5; tie on non-oscillating polars. Lift slopes all within ~0.002 of truth at every Re; GBM overshoots most at 1e5 (0.1228 vs 0.1206).

**Signed-error correlation, cl:** GBM-MLP 0.40-0.47; NeuralFoil with either ~0.39-0.49; **MLP v0 vs tuned only 0.68**. (log10_cd: 0.48-0.68.)

- **Week-1 summary §4.2 is clearly overstated.** If most error were signal the inputs cannot determine, three model classes would fail on the same rows; they share only ~a fifth of their error variance.
- Two MLPs at 0.68: much of an MLP's error is configuration/seed-specific -> a seed ensemble is a promising week-3 option.
- The GBM+MLP average is WORSE than the MLP (0.0409): averaging with a model 1.8x worse hurts even at modest correlation. But it halves the worst cl error (1.72 -> 0.89) — one line for the write-up.

**Named airfoils:**

- s9104: NeuralFoil 0.07 vs every model here 0.55-1.19. Week 1 found s9104's labels suspect; NeuralFoil reproduces them. Simplest explanation: NeuralFoil saw s9104's XFOIL polars in training — concrete (not proven) evidence for the "reference, not contest" caveat.
- goe440 flipped again: 0.735 (v1 v0) -> 0.106 (v2 v0) -> 0.376 (tuned). Out-of-distribution predictions stay unstable run to run.
- goe531 on cl: MLPs best (0.13-0.15) despite the v0 drag blow-up.

### Predictions scored today

||result||
|---|---|---|
|Claude: tuned cl ~0.034|0.0337|✓|
|Claude: goe531 blows up again, raw|0.261 (just over train max)|✗|
|Claude: goe531 clamped stays < 0.26|0.252|✓|
|Claude #5: GBM-MLP cl error r > 0.7|0.40-0.47|✗|
|Claude #6: width flat from 256; wd > width|both wrong|✗ ✗|
|Mine: MLP "mirrors" the GBM (correlation half)|0.40-0.47|✗|

### Addendum — the linear baseline and the full ladder

`fit_predict_linear` (mine): the floor plus a least-squares shift linear in the 18 CST weights, fitted on `train` only. One bug on review: `compute_floor` returns plain numpy arrays, so `.to_numpy()` on them raised AttributeError on fold 0 — removed from both floor lines; the unused `y_test` dropped.

**Predictions** — mine: 0.1. Claude's: cl ~0.085 (**0.0851** ✓), cm ~0.011 (0.0132 ✗), cd ~0.0045 (0.00592 ✗).

**The ladder, cl** (share of the floor's error removed):

```
floor    linear         gbm           mlp_tuned     neuralfoil
0.195    0.085 (56%)    0.061 (69%)   0.034 (83%)   0.033
```

- **Thin-airfoil theory alone removes more than half the floor's cl error.** The GBM adds 13 points beyond it; the tuned MLP 27 — twice what the GBM found. Week 1's "the GBM removes two thirds of the floor's error" was mostly first-order geometry: the check the stub's docstring was written for.
- **By target:** linear removes 68% on cm (the most linear target, as the theory says) and **2% on cd** — drag is not first-order in geometry at all; the nonlinear models do all of it (GBM 46%, tuned MLP 68%).
- **By Re, the physics check passes:** linear removes 66% of the floor's cl error at 1e7 and only 31% at 1e5. Thin-airfoil theory holds at high Re and fails where separation bubbles dominate — what it predicts about itself.
- **The GBM fails like a linear model:** its signed errors correlate more with linear's (cl 0.61, log10_cd 0.65) than with any MLP's; the MLPs correlate with linear at only 0.37-0.43. The GBM captured mostly the first-order part.

**fx62k153 — the mirror image of b707b.** Linear 0.091 on cl; every flexible model ~0.5: GBM 0.49, MLPs 0.57-0.70, NeuralFoil 0.52 (trained independently, same CST inputs). Overlay (cst_shape_check): **the fit is perfect** — dense points, no gap, nothing invented. The lower surface rises above the chord line aft of ~75% chord: heavy aft loading, possibly a flap-type section. Physically ordinary, rare in the corpus. Thin-airfoil theory handles aft camber naturally (alpha_L0 is a linear functional of the camber line, weighted toward the TE), so the linear model extrapolates along exactly the direction where the physics IS linear; the flexible models see an unusual feature combination and overreact. b707b: representation wrong, nothing could be right. fx62k153: representation and label plausibly both fine; **the failure is flexible models extrapolating on a rare but physical shape.**

**Linear as a probe (suggestive, not conclusive):** too smooth to fit fiction. fx62k153 — linear right, everything flexible wrong: extrapolation failure. s9104 — linear wrong (0.84), NeuralFoil right (0.07): consistent with NeuralFoil reproducing suspect XFOIL labels it has seen. goe531 — linear wrong (0.55): consistent with that sweep's implausible labels. Linear misses plenty of ordinary airfoils too; what carries information is "linear right where everything else is wrong".

**Parking lot (week 3 / M4): residual learning on the linear baseline.** Let the flexible model learn the residual on top of floor + linear, not the whole answer. On unseen inputs its prediction then degrades toward thin-airfoil theory instead of extrapolating freely. Candidate cure for fx62k153-type failures and for goe440's run-to-run instability. Sits beside points-as-features.

Committed with the results: `results/figs/cst_overlay_fx62k153.png`.

**Shipped: `mlp_tuned` (raw), no clamp.** The clamp stays available as a caller-side guard; as a default it would hide failures a confidence signal should flag. Confidence signal: open, revisit after this week. Candidates: input distance, an out-of-range flag, seed-ensemble spread, a convergence head.

## 2026-09-29 — Near-duplicate leak measured (scripts/leak_check.py, results/m3_leak_v2.txt)

- 81 of 1609 airfoils have a twin in another fold whose surfaces are within 0.002 chord
  everywhere. Leaving them out moves the shipped model's cl MAE from 0.0337 to 0.0340
  (+0.0003, inside the 0.003 noise bar). **The duplicate leak is negligible.**
- The closest pairs are one section under two names: nacam3/m3, n642415/naca642415,
  sc20714/nasasc2-0714, r140/r140sm. Some are identical shapes under different
  designations (goe523/goe525, sc1094r8/sc1095r8): a data-card line after M3.
  s9104/s9104BTE share a fold, so they never leaked.
- Close relatives are a separate effect: 417 airfoils (26%) have one within 0.005 chord
  in another fold. Without them, cl MAE is 0.0378. Not a leak, since these are different
  sections, but a limit on the headline: it holds for shapes like the corpus, and a shape
  with no close relative in training runs about 12% worse. More evidence for input distance as a confidence signal.

## 2026-09-30 — α frame checked on stcyr234 (scripts/frame_check.py, results/m3_frame_check_v2.txt)

- NeuralFoil's cl polar lines up with XFOIL's only after sliding it 2.65–3.45° along α,
  at every Re (mean 3.0°). The slide cuts their mismatch from 0.19–0.42 to 0.014–0.038.
  **The frame mismatch is real**: about 80% of the 3.67° rotation; the other ~0.6° is
  this airfoil's NeuralFoil-vs-XFOIL difference.
- Direction: XFOIL reaches each cl about 3° earlier. As drawn, the section is pitched
  nose-up, so XFOIL saw more incidence than the nominal α.
- M4 fix: model α = file α + the chord line's nose-up pitch (norm_rotation_deg, sign
  checked). Sign test: stcyr234's corrected α is the file's α plus 3.67°, not minus.
- Write-up §3.5 and week-1 correction 4 updated.

## 2026-09-30 — M3 signed off, tag m3

- Shipped: mlp_tuned (1024 x 5, raw, no clamp). 5-fold airfoil-grouped OOF on data v2:
  cl 0.034, cd 0.00191, cm 0.0045. NeuralFoil large: 0.033, 0.00190, 0.0049.
- Write-up: results/m3_summary.md. Week-1 summary corrected in place (dated block).
- Near-duplicate leak: negligible. 81 of 1609 airfoils have a twin within 0.002 chord in
  another fold; leaving them out moves cl MAE 0.0337 -> 0.0340 (results/m3_leak_v2.txt).
- α frame: mismatch confirmed on stcyr234, ~3° (results/m3_frame_check_v2.txt). Fix in M4.
- Handed on, not started: confidence signal; α-frame fix; seed ensemble; residual learning
  on the linear baseline; points-as-features; regularised CST refit; depth > 5;
  joint vs independent heads; data card v2 additions. Full list: write-up §6.

## 2026-10-06 — M4 week 1: Kästner ch. 24, versioning and reproducibility

Course week 1 done, both graded quizzes passed. Chapter 24 read; three questions answered against this repo.

### Where each version is recorded today

| | Recorded | Not recorded | Fixed by |
|---|---|---|---|
| Code | git commit of the whole repo | which commit produced a result; uncommitted edits | wk 2: tracked runs |
| Data | the airfoil list (manifests, fold file in `configs/`); a label (`DATA_VERSION`, `_v2` in names) | the contents: no hash | Sat 10 Oct: DVC |
| Weights | nowhere: `fit_predict_mlp` discards the network and its `Standardizer` | everything | wk 2: save model + scaler per run |
| Environment | `uv.lock`, every Python package exactly | NVIDIA driver, GPU, XFOIL 6.99 binary, WSL/Ubuntu: prose only | wk 2: log with each run |

- Scripts import each other, so a result's code version is the repo commit at run time, not each script's last commit. `git_hash()` reads HEAD and misses uncommitted edits.
- A manifest lists the airfoils; it isn't the data. A rerun written to the same `m2_polars_v1.csv` would leave no trace.
- `MLP_PARAMS` / `MLP_TUNED` are hyperparameters, the recipe. The weights are the ~4.2M trained numbers plus the scaler's means and stds. Bit-reproducibility means I can regenerate them on this machine, but that's reproducibility, not a record, and M5 needs a file to serve.

### Which commit trained `mlp_tuned`

**Not recorded anywhere.** `eb553d2` in `m3_mlp_tuned_v2.md` is the commit `analyze_cv.py` ran at; Monday's rerun stamped `116b886` over the same predictions. The predictions file carries no commit, and `run_cv.py` printed it to a console nobody saved. git log can narrow it down but not pin it:

```bash
git log --oneline -S "MLP_TUNED" -- scripts/train_mlp.py | tail -1         # first commit defining it
git log --oneline --diff-filter=A -- results/m3_oof_mlp_tuned_v2.parquet   # commit adding the predictions
git diff --stat <first> <added> -- scripts/train_mlp.py scripts/train_gbm.py scripts/cv_harness.py scripts/run_cv.py scripts/versions.py
```

Range: one commit, `ba961b0` (25 Sep, "sweep (30/30) -> MLP_TUNED ... comparison table"), which defined `MLP_TUNED` and added the predictions together. So the model was trained from uncommitted code that became `ba961b0`; whether anything changed between the run and the commit is not recorded. The hash `run_cv.py` printed at training time would have named an earlier commit with no `MLP_TUNED` in it: a commit hash without a dirty flag can point at code that cannot produce the result.

Saturday's gate settles it for the MLP: if fold 0 retrains to zeros at today's commit, today's commit reproduces it. Not for LightGBM: its reruns aren't exact, so the record of where a result came from is all there is. → Every run logs commit, dirty flag, parameters and data hash (wk 2).

### Reproduction gates

Two questions, two thresholds:
- **Is model B better?** The 0.003 cl bar, set by fold and seed variation. For comparisons only.
- **Is this the same pipeline?** The run-to-run variation of identical code, data and seed:

| | This machine | Another machine (CI runner, other GPU) |
|---|---|---|
| MLP | exact: max per-row \|Δ\| = 0 | expect not bit-exact; measure a tolerance there once |
| LightGBM | tree counts exact; MAE within 1e-6 (M3 wk 2) | re-measure there |

- 0.003 is far too loose for this: tuning gained 0.0063 on cl, so a 0.003 gate would pass a silent regression half that size.
- Compare predictions row by row, not just MAE; an average can match while individual rows move.
- Open: LightGBM's per-row max |Δ| has never been measured, only its MAE and tree counts. Measure it once.
## 2026-10-08 — M4: data under DVC; the clean-clone gate passed

- Branch `m4-dvc`: `dvc init`; `dvc add data/raw data/processed`. `data/processed.dvc`
  records 34 files and 58,201,454 bytes, the same file count as on 6 Oct. Remote
  `localstore` is `~/dvc-store/airfoil-surrogate`, a folder on this machine; `dvc push`,
  and `dvc status -c` reports cache and remote in sync.
- Gate, in a fresh clone of `m4-dvc` from GitHub: `uv sync`, `dvc pull`, `dvc status` up
  to date. The clone had no `data/` before the pull.
  - `build_dataset.py --check`: data v2, 295,326 rows, 1,609 airfoils.
  - The dataset rebuilt from the pulled inputs is identical to the pulled
    `m3_dataset_v2.parquet` (`assert_frame_equal`).
  - Retrained and compared row by row with the committed predictions: linear, five folds;
    `mlp_tuned`, fold 0. Largest |Δ| = 0.0 on cl, log10_cd and cm for both.
- So on this machine a clean clone plus `dvc pull` rebuilds the M3 dataset and retrains two
  models bit for bit. It also settles the 6 Oct provenance question in practice: `mlp_tuned`
  was trained from uncommitted code before `ba961b0`, and today's committed code reproduces
  its fold 0 exactly.
- Not covered: the GBM (its gate: tree counts exact, MAE within 1e-6); `mlp_tuned` folds 1–4;
  any other machine, because the remote is local.
- Merged `m4-dvc` into `main`.
## 2026-10-12 — M4 week 2, Monday: parameters out of the code

Branch `m4-tracking`. Applied the `config` step of `m4w2_apply.py`. No modelling work.

### What moved

- Every training parameter now lives in `configs/train.toml`: a `[protocol]` table
  (data version, seed, validation fraction, stopping metric) shared by every model,
  and one `[models.<name>]` table per `--model` name.
- `scripts/train_config.py` (new) reads the file. TOML rather than YAML: `tomllib`
  ships with Python, and PyYAML reads `lr: 1e-3` as a string.
- The old names survive and read from the file: `SEED`, `VAL_FRACTION`, `GBM_PARAMS`,
  `EARLY_STOPPING_ROUNDS`, `MLP_PARAMS`, `MLP_TUNED`, `STOP_METRIC`, `DATA_VERSION`.
  Nothing that imports them changed (`sweep_mlp.py`, `compare_models.py`, ...).
- `run_cv.py`: the three MLP adapters and the `MODELS` dict are replaced by
  `make_fit_predict(name)`, which builds a model from its table. `--model` choices
  are the tables in the file.
## 2026-10-12 — M4 week 2, Tuesday's step done Monday: the saved model

Applied the `bundle` step of `m4w2_apply.py`.

### What changed

- `train_mlp.py`: `save_bundle`, `load_bundle`, `predict_bundle`. One file per
  network holds the weights, the standardiser's four vectors, the feature and
  target lists, each target's range in the training rows, the data version and
  the commit.
- `fit_predict_mlp` takes `save_to` and saves after the best epoch's weights are
  restored. Without it, nothing changes.
- `cv_harness.py` passes a `model_dir` through `run_cv` and `run_fold`.
- `run_cv.py --save-models` writes `models/<model>_<v>/fold<k>.pt`. MLPs only.
- `scripts/check_bundles.py` (new): loads each saved file, predicts its fold's
  rows, compares with committed predictions. Nothing is retrained.
- `/models` is gitignored; DVC takes it on Friday.

### Gates (mlp_tuned, fold 0, 59,407 rows)

- **2a:** with `--save-models`, predictions equal the committed ones, max abs
  difference 0.0. Training took 49 s.
- **2b:** `fold0.pt` (16,897,597 bytes) reloaded in a fresh process on the GPU:
  worst difference 0.0.

### FINDING: GPU-trained, CPU-run differs by ~3e-6

| target | max abs difference, CPU vs GPU |
|---|---|
| cl | 2.7e-6 |
| log10_cd | 2.3e-6 |
| cm | 3.9e-7 |

- Predictions: mine, below 1e-8 (miss). Claude's, 1e-7 to 1e-5 (hit).
- A few tens of float32 rounding steps; likely summation order in the 1024-wide
  layers, compounded over five of them. Unverified.
- Four orders of magnitude below the model's cl error (0.034).
- **M5's serving test cannot use equality.** Tolerance: 1e-5 on cl and log10_cd.

### Three traps the bundle is built around

1. Weights without the standardiser are not a model: they map z-scores to z-scores.
2. `torch.load` refuses numpy arrays by default (`weights_only=True`), so the
   standardiser's statistics are stored as tensors.
3. A file saved from the GPU does not load on a machine without one unless the
   weights are moved to the CPU first or `map_location` is given. The bundle does both.

### Note

`fold0.pt` records commit `fd3c30c`, the commit before this step's edits were
committed. Friday's five-fold run from a clean tree replaces it.

## 2026-10-13 — M4 week 2: MLflow rehearsed in a throwaway folder

`~/scratch/mlflow-try`, MLflow 3.17.1 under uv. Three pretend runs, logged by hand:
params, tags, a 40-point metric curve, a single metric, one artifact.

- Records went to `mlflow.db` (SQLite); logged files to `mlruns/<exp>/<run>/artifacts/`.
- The UI opens in "GenAI" mode by default, where runs appear as "evaluation runs"
  of an LLM app and the overview is traces and token usage. The **Model training**
  toggle at the top left gives the runs table, chart view and Compare.
- `mlflow.search_runs` gives the same records as a DataFrame; the terminal table
  is enough for most checks.
- **What MLflow does not record:** a run from an uncommitted edit shows the same
  commit as the runs before it. The commit tag says what was checked in, not what
  ran. Thursday's step adds a `git_dirty` tag of its own.
## 2026-10-14 — M4 week 2, Thursday's step done Wednesday: every run recorded

- `uv add mlflow` (3.17.1). The lock file bumped `typing_extensions` 4.15.0 → 4.16.x,
  nothing else. Linear and `mlp_tuned` fold 0 reproduce in the new environment:
  max abs difference 0.0.
- Applied the `mlflow` step of `m4w2_apply.py`. `run_cv.py`'s `main()` now runs
  inside `mlflow.start_run`: before training, the model's table and the protocol
  as params, and tags for `git_dirty`, the dataset's md5 and the output path;
  after, the headline MAEs, cl MAE per fold, each fold's training curve (or the
  GBM's tree counts), and the config file and diagnostics as artifacts.
- `git_dirty` is read from `git status --porcelain --untracked-files=no` before
  the run writes anything. MLflow's own commit tag says what was checked in, not
  what ran (Tuesday's rehearsal); this tag says whether the two agree. A run with
  `dirty True` is not citable as a result.
- `scripts/show_runs.py` (new): the runs as a terminal table.
- Store: `mlflow.db` (SQLite) and `mlruns/` in the repo root, both gitignored.
  Run from the repo root, always. The database stores `mlruns/`'s absolute path,
  so moving the repo folder orphans old runs' artifacts. Rerunning rebuilds it.
- First two recorded runs, commit a925f83, dirty False:

| run       | folds | cl_mae  | cd_mae   | cm_mae   | seconds |
| --------- | ----- | ------- | -------- | -------- | ------- |
| linear    | all   | 0.08509 | 0.005923 | 0.01321  | 3.3     |
| mlp_tuned | 0     | 0.03334 | 0.001829 | 0.004493 | 39.8    |
## 2026-10-14 — M4 week 2: the gate, passed Wednesday

All four models from `configs/train.toml`, all five folds, recorded in MLflow,
commit a90ac43, tree clean.

| model | max abs difference vs committed | MAE difference | time |
|---|---|---|---|
| linear | 0.0 | 0.0 | 3 s |
| gbm | cl 4.2e-3, log10_cd 0.0, cm 3.1e-4 | cl 1.4e-7; 15 tree counts identical | 120 s |
| mlp (v0) | 0.0 | 0.0 | 96 s |
| mlp_tuned | 0.0 | 0.0 | 177 s |

- The MLflow table (`show_runs.py --full`) is the README table: cl 0.0851 /
  0.0606 / 0.0400 / 0.0337; cd 0.00191 for the shipped model.
- `--save-models` wrote `models/mlp_tuned_v2/fold{0..4}.pt`, 85 MB. All five reload
  to their committed predictions, worst difference 0.0 (`check_bundles.py`).
- `models/` under DVC: `models.dvc` committed, pushed to the local remote.
- **Clean clone:** `git clone`, `uv sync`, `dvc pull` (1708 files fetched: data and
  models), `check_bundles.py` → worst 0.0. Nothing retrained. This is what M5
  starts from.
- Not in the gate: `mlp_tuned_clamp` (same network, clipped outputs).
## 2026-10-14 — M4 week 2 closed, two days early

**Done:** every training parameter in `configs/train.toml`; every `run_cv.py`
call recorded in MLflow with its commit, clean-tree flag, parameters and data
hash; the shipped model's five fold networks saved under DVC and reloading to
their committed predictions, on this machine and from a clean clone.

**Numbers that changed in my understanding this week**
- GBM reproducibility: tree counts exact, MAE to ~1e-5 (was written as ~1e-6).
- GPU-trained, CPU-run: differs by up to 2.7e-6 on cl. M5's serving test needs
  a tolerance, 1e-5.
- Timings: mlp_tuned 40 s per fold, 177 s for five; GBM 120 s; mlp v0 96 s.

**Left open, on purpose**
- Which model M5 serves: one fold's network, the average of the five, or a refit
  on every airfoil. M5's first decision. The five together also give a spread,
  one candidate for the confidence signal.
- The CI question for week 3: GitHub's runner cannot reach the local DVC remote.
  Either CI runs only data-free tests (config, bundle round trip on a synthetic
  frame, the least-squares gate, ruff) with the data gates behind a pytest
  marker, or DVC gets a real remote now.

**M4 after two weeks:** data and models under DVC ✔ · config-driven ✔ ·
experiments tracked ✔ · a clean clone reproduces M3 ✔ (all four models, all five
folds, today) · pytest and ruff in GitHub Actions: week 3.

## 2026-10-15 — Off-site DVC remote: Backblaze B2

- Bucket `airfoil-surrogate-dvc`, private, region us-west-004; application key `dvc`
  restricted to that bucket, read and write. Free tier: 10 GB stored, egress free
  up to 3× storage; the project uses ~150 MB.
- DVC remote `backup` (`s3://airfoil-surrogate-dvc/dvc`, `endpointurl` set) in
  `.dvc/config`, committed. Keys in `.dvc/config.local` via `dvc remote modify
  --local`, ignored by `.dvc/.gitignore`, never in git. `localstore` stays default.
- Needed `uv tool install --force 'dvc[s3]'`: the plain install has no S3 support.
- `dvc push -r backup`: 1708 files, `Cache and remote 'backup' are in sync.`
- **Gate:** a fresh clone with only `config.local` copied in, `dvc pull -r backup`,
  `check_bundles.py` → worst 0.0 on all five folds. (The clone needed the two
  `dvc remote add/modify` lines because `.dvc/config` was not yet committed.)
- CI decision: GitHub Actions runs the data-free tests in week 3; the data gates
  stay local behind a pytest marker. CI pulls from this bucket at M6, with a
  separate read-only key as a GitHub secret.
## 2026-10-20 — M4 week 3: tests and ruff

- pytest 9.1.1 and ruff 0.17.1 as dev dependencies. `tests/`: 38 data-free tests
  (QC kernels 14, folds 6, protocol 11, torch path 7) and 7 data gates behind
  `-m data`. `uv run pytest -m "not data"`: 38 passed, 11 s.
- Ruff under a named rule set (E4 E7 E9 F I UP B; B905 ignored): 51 findings -> 0.
  31 safe fixes (import order, Optional -> X | None, empty f-strings, typing ->
  collections.abc). By hand:
  - src/airfoil_surrogate/valley_depth.py removed: the 24 Aug prototype, never
    imported, used np without importing it (F821 x5). qc_polars.py owns the kernel.
  - scripts/m4w2_apply.py removed from the repo: last week's one-shot patch script.
  - frame_check.py: the loop's arrays bound as defaults of mismatch (B023 x6);
    output identical to results/m3_frame_check_v2.txt.
  - train_mlp.py: the duplicate "seconds"/"best" keys in the epoch row (F601).
  - fit_cst.py: `l` kept, noqa E741 (u/l pairs, as in the CST columns).
  - E702 x4 split; xfoil.py preflight: `raise SystemExit(1) from None` (B904).
  - run_cv.py: stale noqa F401 comments removed.
- Driver preflight after the fixes: OK, N=160.
- **`uv run pytest -m data`: 7 passed, 344 s.** Dataset check 295,326 rows; fold
  file against the polars; CST gate CL 0.5580; linear < 1e-9; mlp_tuned five folds
  max |diff| = 0; GBM tree counts identical, MAE within 1e-5; five bundles reload
  to 0. The M4 claim as one command, on the development machine. Clean clone: Sat.
- Wednesday's tests, done Tuesday: test_config (8), test_run_cv (9), test_bundles (8),
  test_compare_oof (5). `uv run pytest -m "not data"`: 68 passed, 21 s.
  - test_config: the TOML is the file the code reads; the frozen decisions (mlp v0,
    mlp_tuned 1024x5 wd 1e-2, clamp via params_of) are what the file says; the old
    names in the scripts come from it; a copy with hidden=[8] resolves to [8].
  - test_run_cv: the factory builds each kind from its table; week-1 output names;
    the linear baseline beats the floor and ignores val; headline arithmetic;
    show_runs on a throwaway MLflow store.
  - test_bundles: the saved model reloads bit-identically in a fresh interpreter;
    loads with weights_only=True; refuses reordered features; the standardiser
    travels in the file; check_bundles.py prints worst 0 on its own bundle.
  - test_compare_oof: identical files 0 and exit 0; a planted 1e-3 reported, and
    --tol decides the exit; partial runs compared on their own folds; a missing
    row refused; --trees reports identical / DIFFERENT.
- Ruff caught a check lost in a hand edit of test_config (an unused import was the
  only sign). Restored, not --fixed.
- filterwarnings: ignore DeprecationWarning from mlflow (its own SQLAlchemy calls).

## 2026-10-20 (evening) — torch by group; CI green

- torch out of [project] dependencies into two groups pinned to 2.13.0: cu130
  (default, from the existing unnamed index) and cpu (explicit pytorch-cpu index),
  declared conflicting. `uv export` before and after, comments stripped: identical.
  CPU side resolves to torch==2.13.0+cpu, no nvidia packages.
- .github/workflows/ci.yml: ubuntu-24.04 (named: ubuntu-latest moves to 26.04
  during Oct-Nov 2026), actions pinned by commit (setup-uv no longer publishes
  vN tags; @v10 failed), `uv sync --locked --no-group cu130 --group cpu`, then
  `uv run --no-sync` for ruff and pytest -m "not data" (a plain uv run re-syncs to
  the default groups, i.e. the cu130 wheels).
- Pushing a workflow file needs the token's `workflow` permission; added.
- First green run: 1 min 12 s (install 16 s, pytest 33 s), 68 passed.
- CI checks the code, not the numbers: the data gate stays local until M6.
## 2026-10-20 (night) — the clean clone; M4 closed

- Fresh clone of m4-ci in /tmp, .dvc/config.local copied in, `uv sync`,
  `dvc pull -r backup` (B2), `uv run pytest -vv`: 75 passed in 393 s.
- Eighth data gate: the pulled dataset is exactly what build_dataset.py rebuilds
  from the pulled polars, QC, geometry and folds (the 14 Oct hand check, now a
  test). Clone rerun with it: 76 passed in ⟨T⟩.
- README: M4 done; "From a clean clone" is now uv sync, dvc pull and the two
  pytest commands; what the gates check; tests/ and CI in the layout; the torch
  groups; limitation: CI checks the code, the data gates run here until M6.
- M4 week 3 took ⟨hours⟩, Mon–Tue 3. Week 1: 7, week 2: 7. Not including Deeplearning.ai courses

## 2026-10-26 — M5 week 1, Monday: decisions; features, bundle and geometry into the package

Branch `m5-package`. Mon–Wed of the week's plan done in one evening. 

### Decisions, confirmed before any code

1. **Served model: the mean of the five fold networks**, with their spread (std over
   members) returned per row. Documented error stays the members' five-fold OOF number:
   each network's error on airfoils it never saw. The mean's own error cannot be measured
   on this corpus, since every airfoil trained four of the five. `members=[0]` is the
   one-line fallback.
2. **Four modules, torch and numpy at the core:** `features`, `bundle`, `geometry`,
   `surrogate`. The package never reads `configs/`, never imports `scripts/`, LightGBM or
   MLflow. Rule for what moves: a function moves when the serving path calls it.
   `split_train_val`, `compute_floor`, `git_hash`, `train_config`, `versions` stay in `scripts/`.
3. **Scripts keep their names:** everything moved is re-exported, so no script or test changed.
4. **Refuse α and Re outside the training grid; never refuse geometry.** Odd shapes get
   an answer plus diagnostics (rotation, fit quality, max |weight| > 2, pinned TE,
   out-of-range outputs). No clamp. α from the chord line.
   *Mine:* undecided at first. The aim is a confidence metric that drops in extrapolation
   rather than a refusal. For now refusing is right, because this week's question is
   portability. The ranges live in one place (`features.py`), so the refusal becomes a
   flag when the confidence signal arrives; the member spread is its first candidate (week 3).
5. **The package defaults to the CPU**, so the same input gives the same answer on any
   machine. Training scripts pass `DEVICE`.
6. **Tolerances:** 0 on the GPU, 1e-5 on the CPU.

### Guesses, before any number exists

| | mine | Claude's |
|---|---|---|
| 1. one 41-α polar, 5 members, CPU, warm, from coordinates | < 10 ms | 10–40 ms (CST fit 1–5 ms of it) |
| 2. worst cl difference, CPU path vs committed GPU predictions | < 5e-6 | ≤ 3e-6 |
| 3. check_serving.py, all 1,609 airfoils, GPU | 60–90 s | ~2 min |

Claude's CST share in #1 already looks pessimistic: `fit_cst.py` does 1,628 fits in
~1 s, about 0.6 ms each.

### features.py

- `CST_COLS`, `FEATURES`, `TARGETS`, `ALPHA_RANGE` (−5, 15), `RE_RANGE` (1e5, 1e7).
  `train_gbm.py` imports and re-exports the three lists.
- Gates: 68 passed, ruff clean. The package imports from `/tmp`: `20 3`. The scripts
  can't, because `train_config` opens `configs/train.toml` relative to the working
  directory. That is what a container would hit.

### bundle.py

- Moved from `train_mlp.py`: `Standardizer`, `build_mlp`, `predict`, `save_bundle`,
  `load_bundle`, `predict_bundle`. Three changes: `data_version` and `commit` are
  keyword arguments of `save_bundle`; `load_bundle` / `predict_bundle` default to
  `"cpu"` and accept a string. `train_mlp.py` keeps thin wrappers with the old
  signatures and `DEVICE` as default; `DEVICE` and `to_tensor` stay there.
- **Found on review:** `predict` lost `@torch.no_grad()` in the move. Without it,
  `.numpy()` raises on a tensor that requires grad, so every prediction would have
  failed. Restored before the first run.
- Gates: 68 passed, ruff clean. `check_bundles.py`, GPU: worst 0.000e+00, all five folds.
- **CPU, all five folds** (14 Oct measured fold 0 only):

  | fold | cl | log10_cd | cm |
  |---|---|---|---|
  | 0 | 2.742e-06 | 2.265e-06 | 3.874e-07 |
  | 1 | 3.099e-06 | 2.146e-06 | 7.749e-07 |
  | 2 | 2.623e-06 | 2.265e-06 | 4.172e-07 |
  | 3 | 3.934e-06 | 2.027e-06 | 4.619e-07 |
  | 4 | 4.768e-06 | 2.265e-06 | 3.129e-07 |

  Worst 4.768e-06 (cl, fold 4). Fold 0 was the smallest of the five. The 1e-5 tolerance
  stands, with ~2× margin rather than the 4× assumed. Claude's guess #2 (≤ 3e-6) is
  already beaten by the networks alone; mine (< 5e-6) is still alive.
- Package loads a bundle from `/tmp` with lightgbm and mlflow not imported: both False.

### geometry.py

- Moved from `fit_cst.py`: `N_WEIGHTS`, `N1`, `N2`, `load_coordinates`, `surface_split`,
  `fit_residual`, and `fit_one` renamed `fit_cst18` (return annotation fixed to
  `tuple[dict, dict]`). Paths, `run_gates` and `main` stay in `fit_cst.py`, which
  imports `N_WEIGHTS`, `fit_cst18`, `load_coordinates` and keeps `fit_one = fit_cst18`.
  Only `cst_shape_check.py` imports from `fit_cst` (`RAW_DIR`, `load_coordinates`), so
  no `noqa` needed.
- **Found on review:** a missing `)` in the clip line, and `Path` used but not imported.
  `load_coordinates` now does `path = Path(path)`, so it takes a string too, as the
  API will pass.
- Gates: ruff 7 fixes (unused imports, ordering), clean; 68 passed in 23.6 s.
  `fit_cst.py --gates` identical to Session B: symmetry 4.02e-15, le_weight −8.45e-16,
  te_thick 0.00255, fit_max_dy 1.21e-04, CL 0.5580043715896486.
- **Full refit through the package = `geometry_cst18_v1.csv`, 1,628 rows, check_exact.**
  1.0 s for 1,628 fits. Every input the networks were trained on comes out of the
  package bit for bit.

### Next

Thursday's step, `surrogate.py` (the five networks as one object, `predict_polar`, the
first polar on n0012), moves to Tuesday. Wednesday is now slack. The README sentence for
decision 1 is still to write (Friday).

Hours today: ⟨2⟩

### 2026-10-27 surrogate.py — first polar

- n0012 (fold 1), Re 1e6, member 1, GPU: 40 rows, max |Δ| cl 1.43e-6, log10_cd 7.15e-7,
  cm 9.69e-8. Not 0. Diagnosis:
  - A: serving features vs dataset features 8.3e-17 (one float64 ulp, likely the CSV
    round trip in the dataset build; Gate 3b compared CSV to CSV and couldn't see it).
    Gone after the float32 cast.
  - B1: the dataset's own 40 rows as one batch, same member: identical digits to the
    serving path. B2: the whole fold as one batch: exactly 0.
  - So: batch shape. cuBLAS sums a 40-row matmul in a different order than a 59k-row
    one. predict_members == predict_bundle for the same batch.
- Decision 6 revised: the serving path is held to 1e-5 on both devices; check_bundles
  (whole-fold batches) stays exact on the GPU. check_serving also checks the float32
  features bit for bit, so the tolerance only covers arithmetic order.
- Diagnostics for n0012: rotation −0.0, fit_max_dy 1.21e-4, TE not pinned,
  max |weight| 0.174, no flag.
- Gate 4b, CPU, same 40 rows: cl 1.43e-6, log10_cd 7.15e-7, cm 8.94e-8 (cl and log10_cd
  identical to the GPU 40-row batch).
- Timing, CPU, 16 threads, warm, n0012 at Re 1e6, 41 α: CST fit 0.25 ms; one member 2.54 ms;
  five members (served) 8.41 ms. ~1.5 ms per network, ~0.8 ms fixed. XFOIL median sweep
  ~840 ms → ~100× per polar (week 3 measures it properly).
- Guess #1: mine < 10 ms ✓, Claude's 10–40 ms ✗ (and 1–5 ms for the fit ✗, 0.25 ms).
  Guess #2 on n0012: both ✓; all airfoils on Friday.

###2026-10-27 session 2 check_serving.py — every airfoil through the package 
- For each (airfoil, Re): .dat → fit_cst18 → the member that never saw it → polar, vs
  committed OOF. Inputs checked exact in float32; outputs within 1e-5.
- GPU: 1,609 airfoils, 295,326 rows, 28.7 s. Inputs: 0 groups differ. Worst cl 4.292e-6,
  log10_cd 2.265e-6, cm 7.451e-7.
- CPU: 41.1 s. Inputs: 0. Worst cl 4.768e-6, log10_cd 2.265e-6, cm 7.749e-7: identical
  to check_bundles --device cpu. On the CPU a row's result doesn't depend on its batch,
  so the serving path adds nothing; on the GPU, batch shape is what moves the digits.
- Guess #2: mine < 5e-6 ✓; Claude's ≤ 3e-6 ✗. Guess #3: 28.7 s; mine 60–90 s ✗,
  Claude's ~2 min ✗ (mine closer). All three guesses to me.
- Total time today 90 min
## 2026-10-28 — M5 week 1: the tests; the data gate with serving in it

- Four new test files (no existing test edited): test_features (3), test_geometry (10),
  test_surrogate (15), test_serving_gate (2, marker data). Written against the package
  as it is; each of this week's bugs, planted back in, fails a test: predict without
  no_grad, NaN alpha, every member on fold 0's standardiser, a gap in the fold names,
  load_coordinates given a str. y_range without .cpu() fails only on a GPU, so that test
  is GPU-only (skips in CI).
- Sign of norm_rotation_deg, now a test: lifting the TE by +θ (nose down) reads −θ, so
  positive = the file's section is pitched nose-up (stcyr234 +3.67°).
- `pytest -m "not data"`: 96 passed in 20.9 s. `pytest -m data`: 10 passed in 334.8 s
  (8 M4 gates + dataset grid = ALPHA_RANGE/RE_RANGE + check_serving, all 1,609 airfoils).
- The week's definition of done, met Wednesday.

Hours today: ⟨1⟩

## 2026-11-02 — M5 week 2, Monday: the API, the `train` group, the image (Mon–Wed in one session)

Branch `m5-api`. The week's gate passed on Monday.

### Decisions, confirmed before any code

1. **aerosandbox stays in the image.** A numpy CST fit is parked until after M5, gated on `identical 1628` and `check_serving.py`'s bit-for-bit inputs.
2. **Models by `COPY` from a local `dvc pull`.** Two labels record the git commit and `models.dvc`'s md5, so `docker inspect` says what the image was built from.
3. **A `train` dependency group.** `[project]` = what the serving package imports; the rest of the pipeline goes to `train`, which joins the default groups so `uv sync` and CI are unchanged.
4. **One endpoint and a health check.** `POST /polar` (JSON coordinates, `re`, optional `alphas`, cosmetic `name`) and `GET /health`. pydantic checks the shape of the request; `predict_polar` checks the ranges and refuses with `OutsideTrainingGrid`, which the API returns as a 422 with the same words. A section that can't be fitted is also a 422, never a 500. No `members` field.
5. **A plain `def` endpoint, on the CPU.** FastAPI runs it in a worker thread; the thread count is left alone until week 3's benchmark.
6. **One Dockerfile: three layers, two stages.** `python:3.14-slim` with uv pinned to 0.12.3; layers in the order dependencies → package → models; a `test` stage that runs pytest during the build, and a `runtime` stage without it.

### Guesses, before any number, scored

||mine|Claude's|measured|
|---|---|---|---|
|1. image size, unpacked|2.2 GB, summed from base + models + site-packages ✓ closer|1.3 GB ✗|**1.8 GB**|
|2. cold start, `docker run` → first `/health` 200|< 2 s (host 1.48 s) ✗|4 s, written before the host number|**4.7 s cold, 2.6 s warm**|
|3. `POST /polar` round trip, 41 α, warm, host|~18 ms (8.4 compute + ~10 HTTP/JSON) ✓|12–20 ms ✓|**18.8 ms**|

Running total for M5: mine 5 of 6, Claude's 1 of 6.

### Docker

- Not installed. Installed Docker Engine from Ubuntu's own packages: `docker.io` plus `docker-buildx`, which provides BuildKit, needed for the Dockerfile's `RUN --mount`. Not the snap (sandboxed, BuildKit issues), not podman-docker (a different engine behind the docker command), not Docker Desktop (heavier). ⟨docker Docker version 29.1.3, build 29.1.3-0ubuntu4.1⟩.
- systemd was already on. `sudo systemctl enable --now docker`, then added myself to the `docker` group. `newgrp` doesn't exist on this Ubuntu; `wsl --shutdown` and reopening applied the group, and showed that Docker starts with WSL on its own.
- `hello-world`, `docker buildx version` and `python:3.14-slim` all OK.

### The API on the host

- uv 0.12.3. `uv add fastapi uvicorn` → fastapi 0.143.1, uvicorn 0.54.0. Dev dependency: httpx2 2.3.0, not httpx: Starlette's TestClient warns that httpx is deprecated and supports httpx2 since Starlette 1.2.0.
- `OutsideTrainingGrid(ValueError)` added to `features.py`; `predict_polar` raises it for α and Re. It's still a ValueError, so 96 passed with no test edited.
- Test count stuck at 96: `check_api.py` had been copied into `tests/` instead of `test_api.py`. pytest ignores names that don't start with `test_`, so nothing failed. Moved it to `scripts/`.
- First run with `test_api.py`: 2 failed, 110 passed. Both failures were in the tests: the networks return **float32**, and the stand-in package Claude rehearsed against returned float64.
    - `cd = 10 ** log10_cd` is computed in float32 inside `predict_polar`, so it matches a float64 recomputation to 9e-8 relative, not 1e-12. Tolerance now 1e-6.
    - API vs `predict_polar`: same values, different dtypes (JSON float64, DataFrame float32). float32 → float64 is exact, so the test converts and still demands exact equality.
- The zero-chord test makes aerosandbox divide by zero (RuntimeWarning, now filtered in that test) and makes LAPACK print `** On entry to DLASCL parameter number 4 had an illegal value` twice, straight to the terminal. Expected for that input; the client still gets a 422.
- `addopts = "-q"` is already in `pyproject.toml`, so `pytest -q` doubles it and hides the totals. Plain `pytest` from now on; the Dockerfile's test stage changed to match.
- **GATE 1a:** `112 passed, 10 deselected in 20.71s` (96 + 16).
- **Host cold start**, `.venv/bin/uvicorn` launched → first `/health` 200: **1477 ms**.
- **GATE 1b:** `/health` → `{"status":"ok","version":"0.1.0","n_members":5,"data_version":"v2", "commit":"a90ac43","device":"cpu","torch_threads":16}`. n0012 at Re 1e6 through `POST /polar`: α −5 → cl −0.554 (≈ 0.11/deg), cd 0.00854, cm −0.0029; member spread cl 0.0073, log10_cd 0.0084, cm 0.0023. Diagnostics: rotation −0.0, fit_max_dy 1.208e-4, max |weight| 0.174, no flag, commit a90ac43. The same numbers as the 27 Oct package run and the 14 Oct bundles, now over HTTP.
- **GATE 1c**, from `/tmp`: `lightgbm False mlflow False pyarrow True`. pyarrow comes from pandas, which imports it whenever it's installed (`import pandas` alone → True); our code doesn't use it. Loaded: aerosandbox, casadi, fastapi, matplotlib, numpy, pandas, pydantic, scipy, torch. neuralfoil isn't imported at start-up.

### The `train` group

- `[project]` dependencies: aerosandbox, fastapi, numpy, pandas, uvicorn. `train`: lightgbm, matplotlib, mlflow, neuralfoil, pyarrow, scikit-learn, tabulate (pins unchanged). `default-groups = ["dev", "cu130", "train"]`.
- `uv export` before vs after, comments stripped: **IDENTICAL**, 135 lines. `uv sync` rebuilt only the project itself. `112 passed`; `show_runs.py` still prints the MLflow table.
- The image's view of the lock (`uv export --no-default-groups --group cpu`): **47 lines against 135**. Contains aerosandbox 4.2.8, casadi 3.7.2, fastapi 0.143.1, uvicorn 0.54.0 and torch 2.13.0+cpu; no lightgbm, mlflow, pyarrow, scikit-learn or pytest. matplotlib and neuralfoil still come in through aerosandbox.

### `check_api.py` against the host server

- First run: `FileNotFoundError: 2032c.dat.dat`. The v2 manifest lists names with `.dat`; the v1 manifest didn't. Fixed with `.removesuffix(".dat")`, which reads either form.
- **25 airfoils at Re 1e6, 41 α: round trip median 18.8 ms, p90 19.7 ms, first 54.9 ms (warm-up). All eight columns `0.000e+00`.**
- Compute is ~8.4 ms (27 Oct), so HTTP + JSON + validation is ~10 ms, about half the round trip. Against XFOIL's 0.84 s median sweep: ~45× through the API, ~100× through the package. Week 3's benchmark has to say which one it measures.

### The image

- The five networks are regular files (16,897,597 bytes each; `file` says Zip archive, which is torch.save's format), not links, and DVC is up to date, so `COPY` takes the real files.
- The first Dockerfile copied was Sunday's (`uv:0.11`, `pytest -q`). Today's download had been saved under another name. Fixed the two lines with `sed`.
- Built in about 1.5 min: exporting and unpacking the image took 51.3 s, the dependency install 20.7 s, every other step about 1 s. Writing 1.6 GB of layers costs more than uv fetching it.
- `docker images`: DISK USAGE 2.48 GB, CONTENT SIZE 600 MB. CONTENT SIZE is the compressed layers, what a registry or Hugging Face transfers. DISK USAGE is space taken on this machine; with Docker 29's default storage it most likely counts the unpacked copy as well (not verified). **Unpacked, `du -shx /` inside the container: 1.8 GB.**
- `docker history`: dependencies **1.6 GB**; pyproject + lock + README 401 kB; `src/` 115 kB; package install 86 kB; models 84.5 MB; the slim base makes up the rest. A code edit rebuilds ~200 kB, not 1.6 GB.
- Labels: revision 61f3528, models md5 6bab5bd9a2d4c96b093240adb9f67a6d.dir (= `models.dvc`).
- Claude put the dependency layer at ~1.05 GB, 0.5 GB short. Thursday's per-package table says where the difference is; the CPU torch, casadi and sympy are the suspects.

### The week's gate: the container reproduces the package

- `docker run --rm -p 8000:8000 airfoil-surrogate:m5w2`, then `check_api.py`. `/health`: commit a90ac43, torch_threads 16, same as the host. **25 airfoils, all eight columns `0.000e+00`.** Round trip median 19.3 ms, p90 21.3 ms, first 30.0 ms.
- Checked that the container answered, not a leftover host server. `docker ps` shows the image with `0.0.0.0:8000->8000/tcp`. `ss` shows the port held by a process it doesn't name, i.e. not mine (it would have named my own uvicorn), so a root process: Docker's.
- The zero settles two questions: the CPU build of torch computes these networks bit for bit like the cu130 build on the CPU, and pandas without pyarrow changes nothing.
- Docker's port forwarding costs ~0.5 ms per call (19.3 vs 18.8 ms).

### Cold start of the container

- Clock started before `docker run -d`, polling `/health` every 50 ms: **4715 ms** on the first run (the image's files not yet cached in memory), **2573 ms** on the second. The host takes 1477 ms.
- Even warm, the container takes ~1.1 s longer, despite the smaller CPU torch. Likely causes: Docker setting up the container (isolation, network, port forwarding), and Python's thousands of small file lookups through Docker's layered filesystem. To be split on Thursday: `docker run --rm airfoil-surrogate:m5w2 true` for Docker's share, `-X importtime` inside for the imports.

### Left for the week

- Thu: the tests inside the build (`docker build --target test .`); per-package sizes in the 1.6 GB layer; the cold-start split.
- Fri: README (a _Serving_ block, layout, environment, the limitation: unauthenticated and unthrottled); this entry tidied; merge; CI green on `main`.

Hours today: ~2 (14:00–15:55).

## 2026-11-04 — M5 week 2, Wednesday: the tests in the image, its size, its start-up; week closed

### The tests inside the build

- First `docker build --target test` stopped at collection (pytest exit 4): `OSError: libgomp.so.1`. LightGBM's wheel needs the system's OpenMP runtime, which `python:3.14-slim` doesn't have. Fixed with `apt-get install libgomp1` in the test stage only. The runtime image has no LightGBM (decision 3), so it never needed the library; torch brings its own copy inside its wheel.
- **GATE 4a: 111 passed, 1 skipped, 10 deselected in 17.73s, inside the build.** The skip is the GPU-only test, as in CI. No test needed git or a file kept out by `.dockerignore`. A failing test now fails the build.

### Where the 1.8 GB goes

`du -sm` inside the image, MiB:

|package|MiB|Claude's 1 Nov estimate|
|---|---|---|
|torch (CPU build)|757|~450|
|casadi|221|~250|
|scipy + scipy.libs|139|~110|
|sympy (a torch dependency)|77|not counted|
|pandas|74||
|numpy + numpy.libs|70|~130 with pandas|
|matplotlib + fontTools|65|~60|
|~35 other packages|~126|~50|
|**.venv total**|**1,529**||
|models|81 (= 84.5 MB)||
|Python itself, `/usr/local`|39||

- Claude's 0.5 GB miss on guess 1 is torch (+300) and sympy (+77). torch is half the environment.
- Two levers for after M5, both parked:
    1. A numpy CST fit drops what aerosandbox brings: casadi, scipy and matplotlib, ~425 MiB. Gates: `identical 1628` and `check_serving.py`'s bit-for-bit inputs.
    2. A numpy forward pass drops torch and sympy, ~830 MiB. The served network is 5 Linear layers plus SiLU, a few lines of numpy. It loses bit-identity with training (different summation order), so its gate would be `check_serving.py` at 1e-5, not 0.

### The cold start, split

Second runs, files cached. `-X importtime` itself slows imports, so only the comparison counts:

||container|host|
|---|---|---|
|`docker run --rm image true`: Docker's own start|0.45 s (0.63 s on the first run)|—|
|`import airfoil_surrogate.api`, total|1.60 s|1.25 s|
|of which torch|0.82 s|0.64 s|
|of which aerosandbox|0.29 s|0.27 s|

- The container's extra ~1.1 s when warm (2.57 s vs 1.48 s): Docker's start ~0.45 s, slower imports ~0.35 s, the last ~0.3 s unaccounted (loading the networks, uvicorn, run-to-run noise).
- **The smaller CPU torch does not import faster**: 0.82 s against 0.64 s for the CUDA build on the host. Guess 2's argument, mine and Claude's, was wrong. The CUDA build loads its NVIDIA libraries only when CUDA is first used, so its size costs little at import; and every import in the container goes through Docker's layered filesystem, ~25 % slower here overall. Cold, it goes the other way (torch 1.57 s on the host, 1.34 s in the container): reading the CUDA build's large main library from disk dominates when nothing is cached.

### README

`m5w2_readme.py`, ten checked text replacements: status line; M5 row; test count 96 → 112; a _Serving_ block (uvicorn, `check_api.py`, `docker build` with the two labels, `docker run`, `--target test`, and a paragraph with the gate's numbers); what the data-free tests cover; `api` and the Dockerfile in the layout; the `train` group, httpx2 and Docker under Environment; the API as unauthenticated and unthrottled under Known limitations.



### M5 week 2 closed, Wednesday 4 Nov

- `pytest -m data`: 10 passed in 422.48 s, on `main` right after the merge (run after it, not before as the README asks). 87 s slower than 28 Oct's 335 s; not investigated. - CI on the merge: green, 1 min 9 s
-
**Done:** the served model answers over HTTP (`POST /polar`, `GET /health`) and from a Docker image holding only the package, the CPU torch and the five networks. The image reproduces the package's polars exactly (worst 0.000e+00, 25 airfoils) and runs the data-free tests during its build (111 passed, 1 skipped). The serving package's dependencies are separated from the pipeline's (`train` group): 47 packages in the image against 135 on the dev machine.

**Numbers:** image 1.8 GB unpacked, 600 MB compressed; first build ~1.5 min. Round trip 18.8 ms on the host, 19.3 ms from the container; cold start 1.48 s on the host, 2.6 s (warm) / 4.7 s (cold) from the container. Over HTTP a polar is ~45× faster than XFOIL's sweep; through the package, ~100×.

**Guesses this week:** 1 (size) and 3 (round trip) mine; 2 (cold start) neither. M5 so far: mine 5 of 6, Claude's 1 of 6.

**Into week 3:** Gradio on the API; the benchmark against XFOIL, which must say whether it measures the package or the API, and fix the thread count; the member spread as a confidence signal, measured.

Hours: Mon ~2, Wed ~0.5. Week total ~2.5 against ~7 budgeted.

## 2026-11-09 — M5 week 3, Monday: decisions revisited; Gradio in

Checklist rewritten after going through the six decisions one by one; the first
draft was over-scoped. Week goal: a page where a
user uploads a .dat and gets a polar, from the same container as the API; plus one
speed table against XFOIL.

### Decisions
1. The page calls `predict_polar` directly, in-process. No HTTP between page and model.
2. One program, one port: Gradio mounted on the FastAPI app at `/`; `/polar`, `/health`, `/docs` unchanged.
3. Gradio in `[project]` (the served program now includes the page). Page code in `ui.py`; `api.py` untouched.
4. Page: upload, log10 Re slider (5–7), alpha fixed to the training grid; cl, cd (log), cm vs alpha and cl vs cd; a band for the networks' disagreement; hollow markers where out of range; diagnostics table; CSV; three examples (n0012, clarky, e423).
5. No error claims. Band labelled "disagreement between the five networks". Plus the closest training airfoil and its distance (geometry only). Calibration of either against error: parked after `m5`.
   - My objection to the first proposal (five seeds on one fold): the served five differ by training data, not by seed, so a seed ensemble doesn't reproduce the real spread. And the corpus comes in families: what matters is how close the nearest relative in training is. Hence the distance.
6. Benchmark, minimal: XFOIL vs `predict_polar` on 25 airfoils × 5 Re, surrogate at 16 / 2 / 1 threads.

### Guesses
- Gradio's image cost: Claude +150 MB unpacked; mine none.
- Surrogate, one polar, 1 thread: Claude 22 ms; mine 34 ms (5 × 41 × 4.2M × 2 ≈ 1.7 GFLOP at ~50 GFLOP/s). Known: 8.41 ms at 16 threads; XFOIL 0.84 s (retries off) to ~1.3 s (retries on) per sweep.

### Done
- `uv add gradio` → 6.31.0.
- `DEFAULT_ALPHAS` moved from `api.py` (numpy array) to `features.py` as a tuple of 41 floats; `api.py` wraps it in `np.asarray` at its one use; `test_api.py` imports it from `features` and uses `list(DEFAULT_ALPHAS)`.
- 112 passed, ruff clean. The two `DLASCL` lines are LAPACK complaining about the zero-chord test's NaN matrix: expected.
- `check_api.py`, host: worst 0.000e+00; median 13.5 ms (18.8 ms in week 2: run-to-run variation, nothing on the path changed).
- Gradio hello mounted on FastAPI at `/ui`: works; `gr.File` hands the function a path.

Hours: ⟨2⟩

## 2026-11-10 — M5 week 3, Tue (and Wednesday's step): the page, the section plot, the image

### The page
- `src/airfoil_surrogate/ui.py` (page, plots, `create_ui_app`), `corpus.py` (training shapes, closest airfoil), `scripts/export_corpus_shapes.py`, `tests/test_ui.py`; examples n0012, clarky, e423 copied into `src/airfoil_surrogate/examples/`.
- matplotlib moved from `train` to `[project]` (the page imports it). aerosandbox already pulls it in: `uv sync` reinstalled only the project.
- Run: `uv run uvicorn airfoil_surrogate.ui:app` → page at `/`, API unchanged.
- Section plot added (my idea): the file's points (normalised), the CST-18 fit the networks see, the closest training airfoil. The b707b lesson made visible: if the fit strays from the points, the polar is for the fit.

### Closest training airfoil
- `corpus_shapes_v2.csv`: 1,609 airfoils, 18 CST parameters each, from the v2 dataset; committed with the package.
- Six airfoils are the same shape under two names (fx71l150/fx711530, goe525/goe523, goe802/goe801, naca642215/n64215, nacam3/m3, …), the leak_check twins; with the CSV at 10 significant digits a twin can come out ~1e-11 closer than the airfoil itself. Self-check fixed to accept any match within 1e-8.
- **FINDING: leak_check's distance ignored the leading-edge term.** It used the 16 surface weights only; dropping the TE thickness was deliberate, dropping `le_weight` came along with it. Seen when e423 (large blunt nose) was drawn beside itself: the grey contour lacked the nose. Fixed: all 18 parameters stored and drawn; the distance includes the LE term and still excludes TE thickness. Thresholds (0.2 % same section, 0.5 % close relative) kept from leak_check, which measured them without the LE term. The September leak result has the same blind spot; not rerun.
- A test checks `corpus.surfaces` against aerosandbox's `get_kulfan_coordinates` to 1e-12 on e423.

### What the page shows (real model)
- n0012, Re 1e6: cl(0) = 0, cl(5) ≈ 0.55 (XFOIL preflight 0.558), slope ≈ 0.11/deg, cl ≈ 1.38 at 15°; cd_min ≈ 0.0055. Band nearly invisible: n0012 is in the training set of four of the five networks.
- **n0012 × 1.3 (15.6 % thick, not in the corpus): closest naca0015 at 0.30 % chord, exactly the half-thickness difference (0.6 % / 2).** cd_min ≈ 0.0063 (thicker, more form drag). Band still narrow: a close relative was in training (leak_check's 26 %).
- cm on n0012 is not antisymmetric in alpha and wiggles −0.008 to +0.03, with a dip near 7°; on the 15.6 % section the dip moves to ~9.5°. A feature that shifts with thickness looks like XFOIL physics (transition/separation moving), not network noise. Parked: overlay n0012's XFOIL labels to tell which.
- Screenshot: `results/figs/m5/ui_example.png` (n0012 × 1.3).
- Tests: 132 passed, ruff clean.

### The image (Wednesday's step)
- Dockerfile: `CMD` runs `airfoil_surrogate.ui:app`; nothing else changed (Gradio and matplotlib arrive with `[project]`; examples and the shapes file live under `src/`). `.dockerignore`'s `data/` matches only the top-level folder.
- Size, `airfoil-surrogate:m5w3`: compressed 648 MB (+48 MB on m5w2's 600); unpacked ~2.02 GB (+~140 MB). This Docker's "disk usage" column is compressed + unpacked (m5w2: 2.48 GB − 0.60 = 1.88, matching week 2's 1.8 GB). gradio itself 83 MB; its dependencies the rest. **Guess 1: Claude's +150 MB, hit.**
- Cold start to the first `/health`: 4,964 ms cold, 3,202 ms warm (m5w2: 4,715 / 2,573).
- Page in the container: same results as on the host (naca0015 at 0.30 %; examples load).
- `check_api.py` against the container: worst 0.000e+00; median 15.4 ms.
- Test stage: 131 passed, 1 skipped (the GPU-only test).
- The week's gate, page served from the image, met Tuesday.

Hours: ⟨1.25⟩

## 2026-11-10 (evening) — Thursday's step: latency against XFOIL

`scripts/bench_latency.py` → `results/m5_latency.md`, `results/m5_latency.csv`. The 25
`check_api.py` airfoils × 5 Re = 125 polars of 41 angles; one polar at a time. XFOIL as the
dataset was built (N=160, 10 s timeout, retries on); the surrogate through `predict_polar`
from the .dat file, CPU, warm. Ryzen 9 9950X3D, WSL2, torch 2.13.0.

|                       | median per polar | p90     | vs XFOIL |
| --------------------- | ---------------- | ------- | -------- |
| XFOIL                 | 1.202 s          | 3.534 s | 1×       |
| surrogate, 16 threads | 10.3 ms          | 13.1 ms | 117×     |
| surrogate, 2 threads  | 13.9 ms          | 15.3 ms | 86×      |
| surrogate, 1 thread   | 20.3 ms          | 21.2 ms | 59×      |

- XFOIL returned 85.2 % of the angles; 4 of 125 sweeps hit the 10 s timeout. By Re, 3e5 is
  the slowest (1.69 s) and least converged (74 %): the same minimum the M2 Re de-risk found
  on 10 Sep, on a different set of airfoils.
- Threads barely help: 16 are only 2× faster than 1. 41 rows can't keep 16 cores busy.
  A 2-vCPU host gives ~14 ms, ~86× XFOIL.
- Guess (1 thread): mine 34 ms, Claude's 22 ms, actual 20.3 ms. The work estimate was right
  (1.7 GFLOP); the core sustains ~85 GFLOP/s (Zen 5, AVX-512), not 50.
- 16 threads: 10.3 ms here vs 8.41 ms on 27 Oct (n0012 only, 20 repeats); this is the median
  over 125 different polars.
- This is latency, one polar at a time, not throughput: M2 ran XFOIL at 9.4 sweeps/s on 20
  workers, and the surrogate batches too.
- pytest -m data on m5-ui before the merge: 10 passed in 397 s.

Week 3's gate met Tuesday; Mon–Thu done in two evenings. Hours: ⟨0.5⟩ for evening session

## 2026-11-16 — M5 week 4, Monday: rehearsal at home, the account, the image online, deployed (Mon–Wed in one session)

The week's gate passed on Monday.

### Decisions (all agreed)
1. Deploy last week's image (`m5w3`) unchanged first; changes ship as later revisions.
2. Build on my machine, push to Artifact Registry. No build on Google's side (the models come from DVC).
3. us-west1, 2 vCPU, 1 GiB, max one instance, concurrency 20, sleeps when idle.
4. Three cost stops: Free Trial, $5 spend cap on Cloud Run, one instance at most.
5. Rate limit on /polar: 60 a minute per address (AIRFOIL_RATE_LIMIT).
6. Deploys go through scripts/deploy_cloudrun.sh: refuses a dirty tree, image tagged with the commit.

### Guesses, before any number
| | mine | Claude's | measured |
|---|---|---|---|
| 1. cold start on Cloud Run | 5 s | 12 s | pending (sleep test, Tue) |
| 2. check_api.py vs Cloud Run | not zero, < 1e-5 ✓ | not zero, ~1e-6 ✓ | **4.768e-07** |
| 3. server time, one polar, 2 vCPU | 30 ms ✗ | 60 ms ✗ (closer) | **~100 ms** |

Reference for 3 on this machine: 13.9 ms per polar at 2 threads (bench_latency, model only).

### Cloud Run's limits, rehearsed with Docker at home
| run | torch_threads | median | p90 | worst |
|---|---|---|---|---|
| A: --cpus 2 --memory 1g | 16 | 91.5 ms | 178.4 ms | 0 |
| B: same + OMP_NUM_THREADS=2 | 2 | 18.9 ms | 19.9 ms | 0 |

- Left alone, torch counts the machine's 16 cores and runs ~5× slower inside a 2-CPU limit.
- 2 threads vs 16 changes no digit on this CPU (worst 0 in both).
- Memory after 25 polars: 556 MiB of 1 GiB.
- Idle tab: nothing pending 10 s after a compute. An open page doesn't keep the instance awake.

### Setup
- GitHub token had expired (`git pull`: "Invalid username or token"). New classic token, scopes repo + workflow, expiry after 20 Dec. Old one cleared with `git credential reject`.
- gcloud 593.0.0 (apt, google-cloud-cli).
- Google Cloud account `airfoilsurrogate@gmail.com`, Free Trial from 16 Nov ($300, 90 days, ends ~14 Feb 2027). Asked for a card as an identity check.
- Google created an organization (`airfoilsurrogate-org`) with "My First Project". The console's New project form didn't create a project (no notification), so My First Project was renamed `airfoil-surrogate`. ID: `project-bc3b68b8-da7e-45c2-8cf` (permanent).
- New organizations may block granting access to everyone (domain restricted sharing), so the service is made public with `--no-invoker-iam-check` instead of `--allow-unauthenticated`.
- `gcloud init --no-launch-browser`; its Compute Engine error is harmless (we don't use Compute Engine). Region us-west1; Cloud Run and Artifact Registry APIs enabled.
- Artifact Registry repository `airfoil`, us-west1. `m5w3` pushed in 3 min 59 s (~650 MB).
- Spend cap: "Spend cap enforcement" is offered, but the Scope step shows no project to choose ("limited to one single eligible project"), both before and after the deploy. Likely the billing data lags. Retry Thu/Fri; the Free Trial is the stop meanwhile.

### Deployed
- `gcloud run deploy` of `m5w3`: us-west1, 2 vCPU, 1 GiB, max 1 instance, concurrency 20, `--no-invoker-iam-check`, `--port 8000`.
- URL: https://airfoil-surrogate-504062016617.us-west1.run.app (the older format also works: https://airfoil-surrogate-q3njxh5vhq-uw.a.run.app).
- /health: n_members 5, commit a90ac43, device cpu, torch_threads **4** on 2 vCPU (Cloud Run's default).
- **GATE: `check_api.py --url` → worst 4.768e-07** (log10_cd), 21× under the 1e-5 bar. Not zero: Google's chip sums the matrix products in a different order. Median round trip 210 ms from home (a new encrypted connection per call).
- Server time per polar (curl: first byte − tls − one round trip; 10 calls each):
  | threads | median | range |
  |---|---|---|
  | 4 (default) | 95 ms | 82–110 |
  | 2 (OMP_NUM_THREADS=2) | 109 ms | 99–131 (first call 379 ms: new revision warming up) |
  2 threads didn't help on Cloud Run, unlike Docker's --cpus 2 at home → reverted to the default 4 (`--remove-env-vars`). The deploy script needs no thread setting. One polar is ~5–7× slower than on the Ryzen.
- The page works on the phone over mobile data: examples, polar, CSV, https.
- Memory ~70 % of 1 GiB (home: 556 MiB). Files written by the app (uploads, CSVs, caches) count as memory on Cloud Run. Go to `--memory 2Gi` if it nears 90 % or the logs show out-of-memory restarts.

### Left for the week
- Tue morning: the sleep test (cold start, guess 1; what a tab left open does).
- Thursday's step: rate limit, upload cap, intro sentence, deploy script → a new revision; spend cap retried.
- Friday's step: README, NOTES, `pytest -m data`, merge, deploy from `main`, tag `m5`.

Hours: ~1.5 (15:11–16:38).

## 2026-11-17 — M5 week 4, Tuesday: the sleep test; rate limit, deploy script, revision 4 (Thursday's step); written up

### The sleep test, from the logs
- `curl /health` at 12:20: 0.39 s, so the server was already awake. The logs show why: it woke at 12:18 when I reloaded the old tab on my phone.
- Startups (`gcloud run services logs read … --log-filter='textPayload:"Application startup complete"'`), UTC:
  00:17, 00:28, 00:32 (revisions 1–3, Mon), 01:15, 01:41, 02:08 (visits), nothing for 18 hours, 20:18 (me, today).
- **Cold start = the wait of each request that woke the server** (`gcloud logging read … httpRequest.latency>"3s"`):
  28.9, 28.9, 30.0, 31.3 s → **~30 s**. Guess 1: neither (Claude's 12 s closer than my 5 s).
  At home the container starts in 3–5 s. On Cloud Run: ~2 GB of image over Google's network, and Python, torch, aerosandbox and Gradio imported on vCPUs 5–7× slower than the Ryzen.
- Decision: no fix this week. One instance kept awake would cost ~$19/month; a smaller image without torch (numpy forward pass) stays parked. The page and the README say ~30 s. Each cold start costs ~60 vCPU-s; the free allowance covers ~3,000 a month.
- This morning's slow reload on the phone was this cold start, not the page's size.
- A reload forgets the uploaded file. *Compute polar* with no file gives the page's own refusal ("Upload a .dat file…"), which the log shows as a full gr.Error traceback.

### Thursday's step, done today
- Branch `m5-deploy`.
- `api.py`: `RateLimiter` (sliding window, per address, in memory; off unless `AIRFOIL_RATE_LIMIT` is set) and `client_key` (the LAST entry of X-Forwarded-For: Cloud Run appends the caller's real address, so entries a caller adds in front don't help). A dependency of `/polar` only; `/health` reports `rate_limit`. A refused call gets 429 with `Retry-After`.
- `ui.py`: uploads capped at 1 MB (on Cloud Run uploaded files sit in memory); intro sentence: the first load after a quiet spell takes about 30 s.
- `tests/test_api.py`: six tests. `pytest -m "not data"`: **138 passed** (132 + 6). Test stage of the image builds.
- `scripts/deploy_cloudrun.sh`: refuses a dirty tree; builds, tags the image with the commit, pushes, deploys (us-west1, 2 vCPU, 1 GiB, max 1 instance, concurrency 20, `AIRFOIL_RATE_LIMIT=60`, `--no-invoker-iam-check`). No thread setting: Cloud Run's default 4 measured faster than 2.
- Deployed: image `:865a97b`, revision `airfoil-surrogate-00004-lb7`. `/health`: rate_limit 60. (Its `commit` field still says a90ac43: that's the commit stored in the five network files, the code that trained them. The running code's commit is the image tag.)
- **429 check:** 65 calls in a row, each with a different fake X-Forwarded-For → 60 × 200, then 5 × 429. The limit counts by the real address.
- **Gate on revision 4: worst 1.490e-08** (cd), against 4.768e-07 on revision 1. Same image and code; most likely a different host CPU. "Not exactly zero" depends on which machine Google picks; both are far under 1e-5.
- Spend cap: set: cloud-run-cap, $5

### Written up, merged
- README: status line with the live URL; M5 row done; 138 tests; `deploy_cloudrun.sh` in the Serving block; a Deployment paragraph (Cloud Run settings, gate, ~100 ms per polar, ~30 s cold start, free allowance); the Speed paragraph says where it was measured; the limitations bullet for the live demo; gcloud and the project under Environment.
- `pytest -m data`: 10 passed in 414 s, on the branch before the merge.

### M5, closed
- Definition of done (August roadmap): FastAPI endpoint, Dockerized ✔; Gradio UI ✔; latency benchmark vs XFOIL ✔; deployed to a free or ~$5/month host ✔ (Cloud Run, Free Trial; free allowance ~25 busy hours a month).
- Guesses, week 4: 1 neither (Claude closer); 2 both; 3 neither (Claude closer). M5 overall: mine 6 of 11, Claude's 5 of 11.
- Week 4 hours: Mon ~1.5, Tue ~1. M5 total ≈ ⟨⟩.

Hours today: ~1.

## 2026-11-23 — M6 week 1: decisions

M6 = public release, due 20 Dec; working deadline 17 Dec.

1. **Code license: MIT**, covering the five trained networks in `models/` too. The dataset stays CC BY 4.0.
2. **Calibration:** this week, error against distance to the closest training airfoil, from the committed predictions; the nested run if there's room after the write-up outline.
3. **Public data:** the existing B2 bucket goes public; a read-only HTTP remote becomes the DVC default, `localstore` stays the default on this machine.
4. **What goes public:** the repo with its history and these notes, minus a few personal lines; the weekly checklists come out of the tree (they stay in history).
5. **Where the write-up lives:** decided in the week of 7 Dec; `docs/WRITEUP.md` meanwhile.

- History check: gitleaks 8.30.1, 98 commits, no leaks. `.dvc/config.local` never committed. One identity in the commits (personal address). Largest files ever committed: nine results parquet files, 2–12 MB each, ~75 MB in all; no data or models.
- Tidied for release: three work references, one family reference; the weekly checklists untracked and ignored.
- Public data: B2 bucket `airfoil-surrogate-dvc` made public (24 Nov). Caps page shows storage and download caps only, both No Cap (transactions are free). DVC remote `public` (HTTPS, read-only) is the project default (`df03e39`); `localstore` stays the default on this machine via `.dvc/config.local`.
- **Gate:** fresh clone of `m6-release`, no `config.local`, `uv sync`, `dvc pull` from the public bucket, `uv run pytest -m data`: 10 passed in 522 s.
Download cap $1/day (101 GB: 1 GB free daily, then $0.01/GB); storage uncapped. The gate's pull showed as 147 MB.

## 2026-11-27 — M6: calibration (block 5) and same-shape twins

Guesses first (mine / Claude's): distance–error rank correlation 0.5 / 0.3; spread–error 0.5 / 0.4, error
larger than the spread / 1.5× the spread; the average 10 % better than the worst network / 12 % better than a
typical one. `scripts/calibrate_confidence.py`, run at 33a8aee, clean. The first run (65be9d6, NOTES uncommitted)
was reproduced exactly, nested training included.

- **Distance** to the closest training airfoil predicts error: rank correlation 0.52 for cl (cd 0.37, cm 0.57).
  cl MAE 0.023–0.026 within 0.005 chord, 0.031 at 0.005–0.01, 0.052 at 0.01–0.02, 0.144 beyond 0.02 (26 airfoils).
- **Nested run** (for each fold, 4 networks trained without it, each also without one more fold): one network
  0.0360 (gate passed), their average 0.0296, 18 % better than a typical network and 20 % better than the worst.
  The served average is probably better on new shapes than the headline 0.0337, which is one network per airfoil.
- **The spread** ranks errors well (0.50 per row, 0.80 per airfoil) but is too narrow as a band: ±1 spread covers
  56 % of cl errors, ±2 covers 81 %. A 68 % band is ±1.36 spread; a 95 % band needs ±4.4.
- **Leak check redone with the leading-edge term:** 128 same-section twins across folds (not 81) and 580 close
  relatives (not 417). Two fits of one section can split the nose between le_weight and the first weights.
  cl MAE without the 128: 0.0343. Conclusion unchanged; README counts to update.
- **Same shape, different labels** (`scripts/twin_labels.py`, dce71c2): 82 pairs within 0.002 chord; 17 differ in cl
  labels by more than the headline error. Where an identical copy was trained on, cl error is 0.012 (median of 15).
  - 16 pairs differ in trailing-edge thickness (median label Δcl 0.028). The network sees te_thickness and mostly
    copes; the page's distance leaves it out, so its "same section" message can be wrong for blunt vs sharp versions.
  - 9 pairs differ in coordinate noise (0.037). In all 9 the noisier file has the larger error: the model sees the
    smooth CST fit, XFOIL saw the bumps.
  - 57 differ in neither (0.012).
- **sc1094r8 / sc1095r8**, the worst pair: one section drawn twice, sc1095r8 rotated −0.997° (and its file starts
  at x = 0.9835). The driver sends no NORM, so XFOIL saw one shape at two incidences: cl 0.11–0.12 lower at every
  angle at Re ≥ 1e6 (std ≤ 0.009). The α-frame mismatch (14 Sep) on one shape; drawn nose-down, cl lower, so
  α_chord = α_file + norm_rotation_deg. Check against the 30 Sep stcyr234 note.
- **Guesses:** both correlations mine; both of us underestimated the average.

**Open:** relabel α in the chord-line frame (data v3, everything retrained) or keep it as a stated limitation;
first measure its cost to the headline. The page's distance and trailing-edge thickness. Page wording for the
spread (a ranking; ±1.4× ≈ two in three). A write-up "next" item: run XFOIL on the CST-reconstructed shapes, so
labels and inputs agree by construction, as NeuralFoil's training data does.

Decided: the data rebuild (XFOIL on CST shapes, α from the chord line, twins filtered, new folds) is the milestone after M6; M6 ships v2 with the α-frame mismatch measured.
## 2026-11-27 — Decided: labels on the fitted shapes (data v3), after M6

- Proposal (mine): fit every section in CST-18, take α from the chord line, run XFOIL on the fitted shape written
  back to coordinates (twins filtered), redo the folds, retrain. XFOIL then sees exactly the shape the network sees,
  as in NeuralFoil's data. Fixes the α frame, coordinate noise and trailing-edge mismatches at once.
- Trade: the surrogate becomes "XFOIL on the CST-18 version of each UIUC section"; for a poorly fitted file the
  label belongs to the fit. Acceptable: fit residual median 0.0006 chord, 90th percentile 0.0016.
- Self-checks for the rerun: clean files (rotation ≈ 0, low residual) reproduce their v2 labels to about the panel
  study's spread (median |Δcl| 0.0017); rotated files shift by ~0.11 in cl per degree; sc1095r8 matches sc1094r8.
- Timing: a new milestone after M6. M6 ships v2 with the mismatch measured and this as the next step.

## 2026-12-04 — M6: coordinate licensing; edits via github.dev

- Prof. Selig replied: the UIUC coordinate files are not under any license (not MIT); redistributing them with the
  repo is fine; he asked for the link once it is live.
- `NOTICE` (new): MIT covers the code and the networks, not the coordinate files in `data/raw/uiuc/` and
  `src/airfoil_surrogate/examples/`, which are redistributed with his permission. XFOIL (GPL) runs as a separate
  program and is not redistributed. README License section and both data cards' License row corrected to match.
- README also updated: calibration measured, the α-frame case (sc1094r8 / sc1095r8), the public DVC remote, CI.
- Edited in github.dev, away from this machine: 12bf195, 9a3a143.

## 2026-12-05 — M6: write-up drafted

- AIAA-paper register, impersonal voice: Abstract, Nomenclature, I–IX, Appendix, Acknowledgments, References.
  Drafted with Claude from the records and short interviews; I–VIII reviewed.
- New figures: the failure cases' shapes (file points, the CST fit, the closest training airfoil), the pipeline,
  error against distance. goe531 (14.7 % camber, 33 points) and s9104 (14.6 %) are crescent sections among the most
  isolated shapes in the corpus (0.057 and 0.062 chord from their closest training airfoils): rare shapes, not only
  suspect labels.
- s9104 at Re 1e7 starts at α = −0.5° with cl 1.85; thin-airfoil theory for a parabolic camber line of its height
  gives 1.78 there. Its 1e7 labels may be attached flow on an extreme section, its 1e6 labels (0.52–0.59) separated
  flow. Not decidable from XFOIL alone: a RANS check of a few extreme sections is proposed, not a milestone.
- Decided: no clipping and no clip option; residual learning on the linear baseline is a candidate; extensions in
  order: Re range, compressibility, wider α, n_crit as an input.

## 2026-12-06 — M6: merge, write-up checks, a vacuous data gate fixed

- This machine held an unfinished merge of the 4 Dec commits; concluded as 660e6ce.
- Write-up checks: optimizer AdamW; the funnel's 13 structural exclusions confirmed in `m2_excluded.csv` (4 also too
  thin); per-point iteration counts were not recorded; XFOIL's `DERO` (GDES menu) levels the chord line, `NORM` only
  toggles normalization, and the driver sends neither.
- s9104's file rotation is −0.06°, not 3.6° as the 5 Dec draft said (a degrees-to-degrees conversion). Corrected.
- **Bug: `test_cst_gates` was vacuous.** It asserted that "0.5580" appeared in the output of `fit_cst.py --gates`,
  which prints that reference on every run. It now parses NeuralFoil's CL (0.558004) and asserts |Δ| < 0.02 against
  XFOIL's 0.5580; a planted 0.6 fails it (d606826). The claim held all along; the test did not check it.
- `pytest -m data` with the fixed gate: ⟨fill in: N passed in S s⟩.
