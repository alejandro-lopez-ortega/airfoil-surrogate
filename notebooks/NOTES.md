2026-08-11 Session A 
WSL installed; auto-launch didn't fire, needed `wsl --install -d Ubuntu` manually 
- UNIX user alopezor created 
- nvidia-smi from Ubuntu sees 5090, driver 591.86 / CUDA 13.1 max 
- NEXT: Session B — apt update/upgrade, build tools, uv install

2026-08-11 Session B
	- Updated Ubuntu package index and upgrade
	- Installed build tooling: gfortran
	- Confirmed python
	- Configured git identityPApr
	- Installed uvlmkdir
	- NEXT:Session C: X foil installation
2026-08-13 Session C — COMPLETE. M0 XFOIL requirement met. 
	- Built xfoil 6.99 from christophe-david/XFOIL_compilation, ~40 min, no edits needed - DOUBLE PRECISION (-fdefault-real-8) + -std=legacy. libPlt_gDP.a. Confirms the apt SIGFPE was single-precision numerical breakdown, not a code bug 
	- ACCEPTANCE PASSED: CL 0.5580 @ a=5 (identical to apt), ASEQ 0 6 2 all four alphas, exit 0 - Build log noise = warnings only (F77 rank mismatch, arithmetic IF). Read build logs bottom-up; check the artifact exists, not the scary strings - GFORTRAN_UNBUFFERED_ALL=y still goes in the driver env — cheap insurance
	- Binary on PATH via .bashrc; apt xfoil removed - NEXT (Sat): Session D — PyTorch/CUDA check, NeuralFoil, repo skeleton
	2026-08-14 Session D
	- Created project with uv
	- Built project structure and edited gitignore
	- installed pytorch
	- Passed D5 gate ~110 Tflop/s
	- Installed neuralfoil
	- D7 PASS. NF xlarge vs my XFOIL, NACA0012 a=5 Re=1e6: CL 0.17%, CD 0.31% (matches their published ~0.38%), Top_Xtr 6.2%
	- Cm: use ABSOLUTE error only. Symmetric sections -> Cm ~ 0 -> % error meaningless.
	- FIX in plan success criteria S1.
	- NF predicts ~198 outputs: theta/H/ue_vinf at 32 stations x 2 surfaces = XFOIL's integral BL state variables. Cp = 1-(ue/vinf)^2 comes free.
	- DESIGN QUESTION for M3: predict BL state or predict coefficients?
	- Initialized github repository
2026-08-17 
	- Downloaded UIUC airfoil database
	- 1665 profiles
	- NACA0012 is called N0012
	- 30p-30n.dat cannot be examined by x-foil (3 component foil with slats and flaps deployed)
	- File format is ASCII text, with CRLF line terminators
	- s9104 and s9104BTE files have comments
2026-08-18 Session F — COMPLETE. UIUC audit, 1665 files. 
	- 4 multi-element (30p-30n, cap21c, k2, raf6prop_sm) — detected by point-to-point jump, NOT by TE crossings: high-lift files normalize to stowed chord so only the main element reaches x=1. 
	- 98 files (6%) with names starting T/F — XFOIL name-detection risk, driver must sanitize unconditionally. Whole Wortmann FX family affected. 
	- 1 open contour: naca1.dat = NACA 1-series COWL, single meridional line, not an airfoil. Exclude. 
	- ~130 blunt TE at te_dy>0.005 with te_dx<=0.05. Rotor/prop/LS(1)/turbine roots. Threshold is an M3 resampler decision, revisit then. te_dx/te_dy kept as raw cols. 
	- Thickness routine validated: fx79w660a->0.664, ah93w480b->0.478, fx79w470a->0.464 match the thickness encoded in their designations. 
	- NEXT (Wed): Session G, XFOIL by hand. LOAD/PANE/PACC on clarky.dat, then the NACA 0012 reference gate (CL 0.5580 @ a=5).
2026-08-19 Session G (run xfoil by hand)
	- Run xfoil from file (using pane after file name) and from internal NACA0012 profile and produced polar plot of aerodynamic properties vs angle of attack
	- Summarized the keystroke sequence in python file: xfoil_keystrokes.py
2026-08-19 Session H
	- Wrote XFOIL python runner with two run functions: run_polar_naca and run_polar_from_dat. The handle the geometry load distinction: library profiles are already normalized in number of panels, data profiles are not. the from_dat adds \nPANE which is the CLI command line for remeshing (repaneling) so all profiles use the same discretization. Each runner then calls run_polar, which executes XFOIL and parses the output polar into a dictionary called rows with key the angle of attack and properties "CL, CD, etc"

2026-08-21 Session I — COMPLETE. 
	Driver hardening / deliberate failure injection. 
	Wrote scripts/stress_xfoil.py: I1-I5 as functions returning pass/fail, so they convert to tests/test_xfoil.py at M4 by swapping prints for asserts. 
		-I1 garbage .dat PASS 0/7 converged, no exception, no hang, exits cleanly. 
		-I2 past stall (0-25) PASS 24/26 converged. See finding below. 
		-I3 T/F name bug NEGATIVE RESULT — see below. 
		-I4 hang + orphan Initially FAILED: proc.communicate() closes stdin, XFOIL reads EOF and exits, so no hang was ever created. Fixed by proc.wait(timeout=5) leaving the pipe open, and proc.wait() (not communicate) to reap after killpg. Then PASS, pgrep -x xfoil empty.
		-I5 temp dir leak PASS 0 leaked (set difference on /tmp/tmp*, not a count). 
	-FINDING 1 — T/F name bug is NOT live on this build. fx76120.dat with and without name sanitization gives identical CL to 4 decimals across a=0..6. So our gfortran 13 double-precision build reads the name correctly, contra the UIUC warning. Sanitizing stays in (costs nothing, protects anyone rebuilding on another compiler) but it is insurance, not a load-bearing fix. Affects 98 files if it ever becomes live. 
	-FINDING 2 — XFOIL returns non-physical CONVERGED solutions in deep stall. NACA 0012 @ Re=1e6: clean curve, 0.107/deg linear slope through a=8, CLmax 1.388 at a=16 (matches published 1.3-1.4 at 15-16deg), post-stall decay to a=20. a=21,22 fail to converge. a=23,24,25 "converge" at CL ~0.61, flat with alpha. That flatness is the tell — the integral BL formulation has no validity in massively separated flow and has found a self-consistent state that is not the flow. This matters more than honest failures: a missing row is labelled, a converged-but-wrong row becomes training data. ACTION for M2 data card: decide alpha ceiling. Options are (a) cap at 15-18 and don't model stall, (b) generate wide and flag post-CLmax as low-confidence, (c) keep all and be explicit the surrogate models XFOIL, not reality. M1's -5..15 range is unaffected. 
	-FINDING 3 — FX 76-120 is a SYMMETRIC section, 12% thick, max t at 27.6% chord. Audit gives max_camber 0.0, le_y 0.0, LE at index 48 of 97. CL(0)=0.0000 in I3 is correct, not a corrupted geometry. (Claude predicted camber; wrong.) 
	OPEN ITEMS 
		- te_gap writes NaN on files with valid coordinates (fx76120: 97 points, NaN gap). is_open_contour and is_blunt_te are both correct, so the underlying checks work and only the reported number is missing. Likely fallout from the te_dx/te_dy refactor. Low priority — grep te_gap in scripts/audit_uiuc.py. 
		- I4 duplicates run_polar's kill logic rather than exercising it. Honest fix is a debug flag on run_polar that skips sending stdin. ~5 min, do at M2. 
		- Read src/airfoil_surrogate/xfoil.py properly. Claude wrote the plumbing and the prepare-callback restructure; the parser and keystroke template are mine. Needs to be fully understood before M2 adds parallelism to it. M1 
	GATE STATUS: definition of done is "handles convergence failure and process hangs without human intervention" — that is now demonstrated. 
	Remaining: Session J (20 airfoils -> CSV, physics check, NeuralFoil cross-check, tag m1). Due Aug 30, on track for tomorrow. NEXT (Sat): Session J. Pick 20 from the audit (exclude naca1, 30p-30n and its three element files, the 4 multi-element). Preflight first.

2026-08-21 Session J — COMPLETE. 
	-M1 DELIVERED (due Aug 30, 8 days early). 
		scripts/run_m1.py -> data/processed/m1_polars.csv
		20 airfoils x Re=1e6 x alpha -5..15 step 0.5 = 820 rows EXACTLY.
		No timeouts. All exit codes 0. Preflight passed (NACA 0012 CL=0.5580 @ a=5).
		Overall convergence 536/820 = 65.4% (deliberately low: 5 of the 20 were chosen as edge cases).
	--- PHYSICS VALIDATION (J3 gate) ---
		Lift-curve slopes 0.104-0.115 /deg vs thin-airfoil theory 0.110.        PASS
		n0012 / naca0008 / naca0021: CL0 = 0.0000 and CM0 = 0.0000 exactly.     PASS
		clarky reproduces Wednesday's hand-run polar.                          PASS
		e423 CL0=1.09, CM0=-0.23 — correct for a high-lift Eppler.              PASS
		CD floors 0.004-0.010 across the well-behaved sections.                PASS
		ht22 CM0 = -0.0069 vs -0.08..-0.27 for conventional cambered sections. Reflex confirmed by MEASUREMENT, not by filename. Selection was right.
	--- WHICH AIRFOILS FAIL, AND WHY: FOUR DISTINCT MODES ---
		1. COARSE DIGITIZATION OF THIN SECTIONS  -> 0% convergence
			b737c (45 pts, 10.0% thick), b737d (45 pts, 10.8%), m7 (31 pts, 6.2%).
			b737a (45 pts, 15.4%) converges 39/41 — same file quality, thicker, works.
			So it is point count AND thinness together, not either alone. A supercritical section needs resolution at the LE suction peak and in the aft camber; 22 points per surface cannot describe it. PANE re-panels to ~160 but can only interpolate what was digitized — it cannot recover curvature that was never there.
			M2 LEVER: minimum point count ~50-60.
		2. EXTREME THINNESS, WELL DIGITIZED       -> 0% convergence
			   sc20402: 205 points, so NOT a digitization problem. 2.0% thick, 0.5% camber.
			   XFOIL's integral BL formulation degrades when BL thickness approaches body thickness. x_max_camber = 1.0 (aft loading, supercritical signature).
			   M2 LEVER: thickness floor ~4%.
		3. EXTREME THICKNESS                      -> two OPPOSITE failures, same family
			   fx79w470a (47%): 0/41 converged and burned 34 s doing it — 30x the runtime of
			   any other case. Expensive failure.
			   fx79w660a (66%): 41/41 "converged" and every value is FICTION. CL rises to 0.236 @ 2.5deg, FALLS to 0.228 @ 5 and 0.212 @ 7.5, then climbs to 0.79 @ 15.
			   Lift decreasing with incidence and recovering is not a thing airfoils do.
			   CD 0.05-0.13, ~10x normal. 41 self-consistent solutions describing no flow.
			   THE SECOND IS THE DANGEROUS ONE. A missing row is labelled; a converged-but wrong row becomes training data.
			   M2 LEVER: thickness ceiling ~30%, and per-case timeout well below default(34 s x 8,325 cases is a lot of wall clock spent on cases that fail anyway).
		4. WARM-START PATH DEPENDENCE             -> isolated spurious dropouts  ***
				n0012 fails at EXACTLY -2.0 and +2.0 while +/-1.5 and +/-2.5 converge.
				e423 at 5.0, 8.5, 13.0. b737a at -1.0 and 7.0. Isolated single-alpha holes in the middle of the linear range.
				PROVED: cold-start, one alpha alone -> a=2.0 converges, CL=0.2142, identical to Wednesday's upward sweep. a=-2.0 gives -0.2142, perfectly antisymmetric.
				CONCLUSION: `converged` is NOT a property of (airfoil, alpha, Re). It is a property of the PATH TAKEN TO REACH IT. ASEQ marching from -5 carries a BL state that poisons specific points. ~2% of M1 rows are mislabelled for reasons with nothing to do with aerodynamics. This is the strongest argument for the design decision not yet implemented: sweep OUTWARD FROM ZERO with INIT between directions, so no point inherits a state from 20 deg away. Plus a cold-start retry for any alpha that fails —cheap, since failures are a small fraction, and it converts most spurious failures into real data.
				WHY IT MATTERS AT M2: NeuralFoil-style confidence heads train on this exact flag. Teaching a model that XFOIL fails at a=2 on a NACA 0012 is teaching it noise.
	--- CONTRAST WORTH KEEPING ---
		Isolated single-alpha failures  = artifact (mode 4).
		Contiguous BLOCKS of failures   = real (sc21006 fails 3.0-15.0 continuously, rc0864c fails everywhere but 4 points).
		That distinction is a usable heuristic for auditing M2 output at scale.
	--- CARRIED TO M2 DATA CARD ---
		- Exclusion criteria now have evidence: min point count, thickness floor/ceiling, multi-element, open contour.
		- Alpha ceiling still undecided (deep-stall false convergence, Session I finding).
		- Sweep direction / INIT / cold-start retry to be implemented.
		- Document that convergence labels are path-dependent unless the sweep is fixed.
	M1 GATE: all criteria met. Tagged m1.
2026-08-21 Session K
	-Sweep partition, cold-start retry, panel-count decision. Three findings, one of which retracts a conclusion from Session J.
	-Headline
		| run | converged | note |
		|---|---|---|
		| Session J (single ASEQ, -5 -> +15) | 536/820 = **65.4%** | baseline |
		| Session K (outward from 0, + retry) | 624/820 = **76.1%** | |
		| ... excluding the 4 still-dead airfoils | 614/656 = **93.6%** | |
		Attribution: **partition +80 rows, retry +8.** The outward march is doing almost all the work. The retry is worth keeping, but as a label correction, not as a convergence lever
	-RETRACTION: failure mode 1 was wrong
		Session J recorded three B737 sections failing at 0%, 0%, and 95% and attributed it to coarse digitisation of thin supercritical shapes (~45 pts). That produced a proposed minimum-point-count exclusion of 50-60 for M2. Marched outward from zero, b737c goes 0% -> 100% and b737d 0% -> 97.6%.
		The physics is clean:
		| | slope (per deg) | CL(0) | CD_min |
		|---|---|---|---|
		| b737a | 0.1116 | +0.1367 | 0.00957 |
		| b737c | 0.1105 | +0.1408 | 0.00562 |
		| b737d | 0.1099 | +0.1512 | 0.00523 |
		Thin-airfoil theory gives 0.110/deg. Positive CL(0) for cambered sections. Nothing wrong with these airfoils at all. They were being destroyed by the sweep direction. Marching in from -5 deg poisons the boundary layer state before the solver ever reaches the linear range.
		-Consequence: the minimum-point-count exclusion has no evidence behind it any more.** m7 (31 pts) is still 0%, but that is now n=1, not a family of three. Do NOT put a point-count filter in M2 on this basis -- it would have excluded hundreds of UIUC files for a defect that was ours, not theirs.
		The thickness floor still stands: sc20402 (2% thick) went 0% -> 7.3%, and the three points that converged are all at or below 0 deg lift.
	 -Retry cascade: works, small, and does not distinguish truth
		 8 recoveries out of 820. Confirmed working end-to-end:
		n0012 @ +2.0 recovered cold, CL = 0.2142, matching the hand-run value
		sc21006 recovered a contiguous 1.0-2.5 block, 4 points
		e423 @ 5.0 recovered
		n0012 @ -2.0 is the one remaining failure in that airfoil, and it does not recover. Run by hand: it genuinely does not converge cold either. So it is NOT a bug in the down-direction retry, and NOT a warm-start artifact -- it is the same class as e423 @ 8.5. Failure mode 5 confirmed on a second airfoil, and notably on a symmetric section where +2.0 converges and -2.0 does not. The solve is not symmetric even where the geometry is.
	-Caution for the data card: one of the 8 recoveries was fx79w660a @ -3.5.
	That airfoil is still 100% "converged" and still producing fiction -- CL rises to 0.298 at 4.0 deg, falls to 0.273 and 0.228, then recovers. The retry recovers LABELS, not TRUTH. Mode 3 is untouched by anything in this session, and the thickness ceiling is still the only defense against it.
	-Panel count: N = 160, decided
		Ran the full M1 set at N = 160 / 200 / 260 / 320, retry off.
		The finding that decided it: hangs
		| N | hangs | which |
		|---|---|---|
		| 160 | **0/20** | -- |
		| 200 | 3/20 | sc20402, m7, b737c |
		| 260 | 3/20 | m7, rc0864c, e836 |
		| 320 | 3/20 | goe531, rc0864c, b737c |
		All pinned at exactly 120.1s (the timeout). e836 @ N=260 hung mid-sweep with 15 points already written, so this is a non-terminating solve, not a stuck prompt. Unpredictable from geometry: b737c hangs at 200 and 320 but runs in 3.1s at 260.
		N=160 was run through the same PPAR block, so the paneling commands are controlled for. The difference is N alone.
		At 15% incidence over M2's ~1,650 jobs, higher N would mean hundreds of 120-second stalls. That alone settles it.
	-Value convergence: real but negligible
		Median |deviation| from N=320, over 447 points on 13 airfoils that converged at all four N and never hung:
		| N | CL | CD | CM |
		|---|---|---|---|
		| 160 | 0.261% | 0.726% | 1.370% |
		| 200 | 0.178% | 0.457% | 0.804% |
		| 260 | 0.071% | 0.215% | 0.289% |
		Monotone, roughly halving per step, **no plateau**. Panel independence is not reachable within a sane budget.
		In absolute terms: median CL spread across all four N is **0.0017**, which is 0.07% of the dataset's CL range (~2.59).
	-Why not converging is acceptable
		The dataset defines a SOLVER CONFIGURATION, not truth. A fixed N gives a fixed bias that the model learns consistently. Panel independence would only matter when comparing against experiment. Any surrogate's own error will be an order of magnitude above 0.07%.
		Session J's 0.6% observation on e423 was real, but it was measured near separation on a high-lift section -- the worst case, not the typical one.
	-Cost, for the record
		Median runtime per airfoil, hangs excluded: 0.84s / 1.42s / 2.12s / 2.67s = 1.00x / 1.69x / 2.53x / 3.18x.
	-Decision
		-N = 160 for the entire M2 dataset.** Zero hangs, cheapest, truncation well below model error, M1 remains comparable, and preflight's 0.5580 reference stays valid -- it is the N=160 value exactly.
		-Do not vary N within a dataset and never use it as a retry lever: a point recovered at a different N carries a systematic offset correlated with difficulty, present exactly at the hard points and absent everywhere else.
	-Where failures now live
		196 remaining, of which ~164 are the four dead airfoils (m7, fx79w470a, sc20402, rc0864c). Above that floor of ~4 per alpha, the residual concentrates at alpha = 14.5 (9) and 15.0 (8). That is stall, not artifact -- which is what the alpha ceiling question is for.
		Down sweep 40 failures, up sweep 156. Asymmetry expected: the up sweep is 31 alphas to the down sweep's 10, and stall lives at the top.
	-Carried into M2
		1. **N = 160**, fixed, documented. DECIDED.
		2. **Minimum point count** -- WITHDRAWN, no evidence.
		3. **Thickness floor 4%** -- stands (sc20402).
		4. **Thickness ceiling ~30%** -- stands, and is the ONLY defense against mode 3 (fx79w660a). Retry does not help here.
		5. **Alpha ceiling** -- still open. Residual failures cluster at 14.5-15.0.
		6. 6.Per-case timeout -- now demonstrably load-bearing, not just insurance. 20s caught six hangs across the panel study. Keep it well below the default; consider 30s at N=160 given median 0.84s.
		7. **Parallelism** -- still unexercised. Session L.
	-Schema changes this session
		Added: `sweep` (per-row, not per-run), `converged_via` (march / cold_retry / null), `n_panels`.
		Renamed: `top_itr`/`bot_itr` -> `top_trans_idx`/`bot_trans_idx`. They track panel count exactly (160.0 at N=160, 200.0 at N=200) and pair with Xtr = 1.0. They are transition node indices, not iteration counts.
		Removed: `a_step` from meta -- meaningful only for a uniform grid, and a stale value would look authoritative.
	-XFOIL quirks added to the list
		- `ASEQ` with a zero delta produces **no points and no error**. Single alphas must use `ALFA`
		- `PACC` keeps accumulating across `INIT`. Verified by hand.
		- `PPAR` changes the parameter; `PANE` applies it. Two blank lines back out of the sub-menu.
		- XFOIL can enter a non-terminating solve at higher panel counts. Not a prompt hang -- it writes points first, then stops.
2026-08-21 Session L
	Parallelism de-risk. Ran a day early, on the back of Session K. This was the last unexercised piece of Phase 0.
	-Result
		100 UIUC airfoils x 1 Re x 41 alphas = 4,100 rows, at N=160, retry on.
		| workers | wall | throughput |
		|---|---|---|
		| 1 | 183.4s | 0.55 job/s |
		| 20 | 33.3s | 3.00 job/s |
		5.5x speedup. 4,100/4,100 rows. Zero exceptions.
	-Equivalence: PROVEN
		`diff <(cut -d, -f1-8 parallel.csv) <(cut -d, -f1-8 serial.csv)` -> empty.
		Columns 1-8 (airfoil, re, mach, alpha, sweep, converged, converged_via, n_panels) are byte-identical across all 4,100 rows. Same row order, same convergence labels, same retry attribution at 1 worker and at 20.
		max |diff| = **0.0** for cl, cd, cdp, cm, top_xtr, bot_xtr.
		The full-file diff DOES light up every row, because `runtime_s` is per-job wall clock and can never match. That is expected. For future comparisons use `cut -d, -f1-18` to drop it -- do not drop the column from the file, the timing data is wanted.
		Determinism is not accidental. `as_completed` yields in FINISH order, so results are keyed by (airfoil, re) into a dict and the CSV is assembled by walking the ORIGINAL `jobs` list. The dict is used for random access only, never iterated. Change that and the byte-identical property goes away, along with the ability to run this check at all.
	-Resource hygiene: CLEAN
		`pgrep xfoil` -> empty. No orphans, no zombies.
		`/tmp` -> 16 entries, none matching `tmp????????`
		20 workers each created and destroyed a temp dir with an af.dat and polar files, and left nothing. Design decision 5 holds under concurrency.
		Baseline for future runs: 16 entries, zero `tmp????????`.The second clause is the check; the count will drift with editor sessions.
	-Threads, not processes
		`ThreadPoolExecutor`, not `ProcessPoolExecutor`. The GIL is irrelevant here because almost no Python bytecode executes: each task builds a keystroke tring, calls `Popen`, and blocks in `communicate()`, which RELEASES the GIL while waiting. Twenty threads sitting in `communicate()` hold zero GIL between them; twenty XFOIL processes run genuinely parallel under the Linux scheduler. Duty cycle of contended Python is roughly 0.1%.
		Threads then avoid pickling, avoid fork-safety questions, share the results dict directly, and handle Ctrl-C better. `--executor process` exists as a one-word switch if this ever needs re-proving.
		-NOTE FOR M3: this stops being true the moment real work moves into Python. LightGBM and PyTorch are fine (C++ inner loops, GIL released). A pure-Python CST parameterization of 1,600 airfoils is not -- that one wants processes.
		`submit` + `as_completed` rather than `map`, i.e. dynamic rather than static scheduling, because runtimes span 0.6s to the timeout. See below.
	-The straggler problem, and what it costs
		Progress trace
		 25/100    4.0s   6.22 job/s
		 50/100    6.5s   7.72 job/s
		 75/100    8.1s   9.22 job/s
		100/100   33.3s   3.00 job/s
		Jobs 1-75 took 8.1s. Jobs 76-100 took 25.2s. One airfoil (`ag47c03`) hung and
		held a worker for the full 30s timeout while the other nineteen ran dry.
		So: **33.3s is ~8s of work plus ~25s waiting on one straggler.** True throughput was tracking ~9.2 job/s, and the 9.2-minute extrapolation for M2 is pessimistic -- the tail is one hang, not a per-job cost.
		-ACTION: lower the case timeout to 10s. The timeout is now a SCHEDULING parameter, not just insurance. Every hang costs a worker-slot for its full duration at the end of the batch. Median sweep at N=160 is 0.84s; 10s is still a 12x margin over the median and cuts straggler cost by two thirds.
		Open question for M2: with ~1,650 jobs at 5 Re, hangs will not all land at the end. Worth checking whether the tail is still visible at that scale or whether it averages out.
	-Population numbers (first real ones)
	The M1 set of 20 was hand-picked to be pathological. This is 100 arbitrary UIUC airfoils, and these are the numbers the data card should quote:
		- **91.1% convergence** (3,737/4,100) vs 76.1% on the M1 set
		- **Retry recovered 63/154 attempts = 41% hit rate**, and 1.5% of all rows. Far better than the 8 recoveries on the M1 set. On this evidence the retry earns its place properly, not marginally.
		- 1 hang in 100 at N=160. Session K saw zero hangs in 20 at N=160, so this is the first. 1% is livable given the timeout catches it.
		- `ag47c03` is the only hang so far at N=160. Worth checking at M2 whether hangs correlate with anything (thickness, point count, camber) -- if they do, that is a cheap pre-filter; if they do not, the timeout is the only defense.
	-Incidental finding
		-`2032c` fails the entire down sweep from -5.0 to -3.5, then converges from -3.0 inward. A contiguous failure block at the FAR end of the sweep. Because `down` marches outward from -0.5, the first failure in march order is -3.5; the retry attempted that one, failed, and stopped. Correct behavior, but worth remembering when reading where the residual ~9% lives -- the retry by design never touches the far end of a long failure block.
	-Phase 0 status
		All four M1 open items are now closed or decided:
		1. Sweep direction / INIT / cold-start retry -- **DONE** (Session K)
		2. Exclusion criteria -- thickness floor/ceiling stand; point-count **WITHDRAWN**. Sunday's session.
		3. Alpha ceiling -- **STILL OPEN.** The only remaining M2 unknown.
		4. Parallelism -- **DONE.** 5.5x, equivalent, clean.
		5. Plus, from Session K: N=160 fixed, per-case timeout demonstrably load-bearing.
		M2 remains slipped to Sun Sep 13 by design. Nothing about today changes that; it just means the September week is data card and analysis rather than debugging.
2026-08-24 **Alpha ceiling: no global cap.** 
	-Keep α ∈ [−5, 15]. 63/96 airfoils stall in range, peaks 2.5°–14.5°, median 12.5°; a 12° cap would keep 86.6% of rows but discard the CL peak of 33 airfoils. 
	-Instead: `post_stall` derived per (airfoil, Re) at load time, ~8% of rows. 
	-Fiction is a separate, airfoil-level problem — `valley_depth` > 0.05, which gives fx79w660a 0.1545 against ≤0.010 for every other M1 airfoil. QC lives in a downstream pass, not in the driver, so thresholds can be revised without regenerating.
2026-09-07 M2 start! Session 0 completed
	-Reviewed latest GIT
	-Rerun preflight for verification
	-Now resolve_xfoil_bin in xfoil.py and N_PANELS_DEFAULT=160 global
	-Main xfoil.py now calls preflight or panel_scan (sensitivity study with number of panels on NACA0012)
	-Always run uv run python instead of python3
**2026-09-08= Session M (cont).** 
	-A2/A4 landed. par=ser on f1–8, f1–16 identical `batch_derisk.csv` — refactor behaviour-preserving on real data. Retry 63/154 unchanged at `RETRY_TIMEOUT_S=3.0`, so no retry was near the old 15 s ceiling; change cost zero rows. 
	-Wall 13.2 s / 132.8 s = **10.1× on 20 workers** (was 5.5× on Aug 21; tighter retry timeout on the 91 non-recovering retries, plus warm cache). M2 extrapolation **~18 min**. Straggler tail still visible (rate falls 9.86 → 7.58 on the last quarter, `ag47c03` at 10 s) but should wash out at 8,250 jobs. Serial rate rises monotonically 0.46 → 0.75 job/s across the run — the alphabetically-first 25 airfoils are a slower workload, so per-job extrapolation from `--limit 100` is conservative.
	-te_gap fixed and audit rerun. Column was circular — recorded only when `is_blunt_te` was already true, so its minimum was the threshold. Now always measured, plus `te_dx`/`te_dy`. Distribution: median exactly 0, no bimodality across 0.001–0.02 (502/395/135/37/16), so 0.005 is arbitrary. **Blunt TE is a descriptor, not an exclusion** — XFOIL handles finite TE thickness; no airfoil excluded on it. `naca1.dat` identified as `NACA-1 COWL`, a nacelle inlet profile: single surface, (1,1)→(0,0), te_gap = √2. Not an airfoil. Largest blunt TEs (`ah93w480b` 0.234 @ 48% t/c, `fx79w660a` 0.085 @ 66%, `fx79w470a` 0.064 @ 46%) are the thickest sections — same population the 30% ceiling removes for mode 3 fiction. Check the correlation Thursday.
2026-09-09: qc_polars.py written
	-Creates a quality control with statistics for each airfoil, Re pair. From the rows.csv into a qc.csv with airfoils x Re rows, matches meta ordering
2026-09-10:config and manifest.
	-Ncrit.Was never set, so every run to date used XFOIL's default of 9 implicitly. Now explicit via `VPAR` / `N {NCRIT}` in `build_keystrokes`, module constant beside `N_PANELS_DEFAULT`, recorded in `meta`. **Preflight unchanged at 0.5580**, which confirms 9 was already in force — a documented decision replacing an inherited default, with proof they're the same. `iters=200` also now in `meta` (XFOIL's own default is 10, so this materially changes what "converged" means). Keystroke string eyeballed: all four load-bearing blank lines present, `INIT` between sweeps only.
	-Plumbing. `load_airfoil_profiles` into the package; `run_batch.py --airfoils` reads a filename list, `#` comments stripped, overrides `--limit`. `run_m1.py` deleted — D1 closed.
	-Re de-risk, 20 M1 airfoils × 5 Re, 100 jobs, 20.4 s, 77.0% converged, 10 hangs (all `m7` / `rc0864c` / `fx79w470a`). **Re = 1e6 reproduces `m1_polars_sweep.csv` exactly** on `converged`/`cl`/`cd`/`cm` — regression check on every edit since Monday.
	
| Re  | conv  | slope (R²≥0.95) | median R² | truncated |
| --- | ----- | --------------- | --------- | --------- |
| 1e5 | 78.5% | 0.1250 (n=16)   | 0.9631    | 6/19      |
| 3e5 | 70.7% | 0.1112          | 0.9922    | 6/18      |
| 1e6 | 76.1% | 0.1073          | 0.9989    | 9/18      |
| 3e6 | 79.4% | 0.1100          | 0.9998    | 13/18     |
| 1e7 | 80.2% | 0.1113          | 1.0000    | 13/17     |
	-Grid decided: 1e5, 3e5, 1e6, 3e6, 1e7. Half-decade spacing, keeps 1e6 so all prior baselines stay comparable. Convergence is U-shaped with its minimum at 3e5, not at the low end — the feared low-Re collapse did not happen.
	-Finding 1 — the Re=1e5 slope anomaly is physics, not a bad fit. Median 0.1250/deg survives dropping every fit with R² < 0.95 (16 airfoils), and sits _above_ the inviscid thin-airfoil value of 0.1097, which viscous effects cannot produce. Laminar separation bubbles: the bubble shortens with incidence, acting as added camber. Median R² falls to 0.9631 with 3 airfoils under 0.95, so the curve is measurably less linear too. `slope_r2` is what distinguished this from a fitting artifact. **Data card: `slope_linear` needs `slope_r2` beside it below ~3e5.**
	-Finding 2 — truncation runs opposite to expectation.** Groups with `a_clmax == a_max_conv` rise from 6/19 at 1e5 to 13/17 at 1e7; median `a_clmax` reaches 15.0 (the sweep ceiling) at Re ≥ 3e6. Stall moves to higher alpha as Re rises, so **α ≤ 15° is the binding constraint at high Re, not convergence.** Keeping α ∈ [−5, 15]: extending to 20° costs 24% runtime, reopens the Aug 24 decision, and pushes thick sections deeper into mode 3 fiction. `cl_max` is a derived quantity — a model that predicts CL(α) gives it wherever the curve is captured. **Data card rule: `cl_max` is a stall value only when `a_clmax < a_max_conv`; report the fraction per Re.**
	-Finding 3 — A3 did not materialise. Retry attempts are flat across Re (37/33/27/23/36), total retry wall 5–14 s per 20 jobs. The worry that scattered low-Re failures would multiply contiguous failure runs and blow up the cascade is not borne out. `RETRY_TIMEOUT_S = 3.0` holds.
	-Manifest. `build_manifest.py` → `configs/airfoils_m2.txt` (+ `m2_included.csv`, `m2_excluded.csv`). **1,665 → 1,628 accepted, 8,140 jobs.** Screens: multi_element 4, not_normalized 9, open_contour 3, too_thin 16, too_thick 12, no_thickness 1 — overlapping, 37 distinct. `c_not_normalized` must be `~is_normalized`, not `(x_min<0)|(x_max>1)`: the boundary test flagged 76 files on seventh-decimal digitisation noise (`naca23012` among them) while missing the five sub-chord slotted elements that sit _inside_ [0,1] without spanning it. `no_thickness` fires only on `naca1`, where the LE is the last point so the surface split is undefined.
	-Every criterion is geometric and a priori. `m7` and `rc0864c` hang at some Re and not others and stay in — excluding on solver outcome would void the convergence rate the data card reports.
	-Extrapolation from the de-risk says 28.1 min, pessimistic (that set is deliberately pathological, 10 hangs in 100 jobs). **Budget 20–45 min tomorrow.**
2026-09-10 M2 dataset v1 generated.
	-Smoke test 51 airfoils × 5 Re: 10,455/10,455 rows, 0 exceptions, 90.7% converged, 39.9 s. Schema confirmed on real multi-Re data.
	-**Full run: 1,628 airfoils × 5 Re = 8,140 jobs → 333,740/333,740 rows, 0 exceptions, wall 864.6 s (14.4 min), 9.41 job/s sustained on 20 workers.** 40 MB rows + 2.6 MB meta. `pgrep xfoil` empty, 0 orphan temp dirs.
		-**Convergence 88.6%** (295,653/333,740). Sits between the 91.1% single-Re figure and 77.0% on the pathological M1 set — plausible for a real population across five Re.
		-**Hangs 346/8,140 = 4.25%**, up from 1/100 at Session L. First measurement with Re spread. At 10 s each ≈ 58 worker-minutes, ~20% of total worker time, fully absorbed by the timeout.
		- **Retry 8,039/14,938 recovered = 53.8%**, 1.84 attempts/job, against 41% and 1.5/job at single Re. **A3 resolved from the opposite direction to the one feared**: retry cost did not explode, and the retry earns its place _more_ at multi-Re than at 1e6 alone.
		- **Session L's straggler-tail question: answered, it washed out.** Rate reached ~9.5 job/s by job 1,500 and held. Final 15 jobs took 8.6 s — 1% of wall, against 75% at `--limit 100`. Spreading hangs across 8,140 jobs rather than bunching them in the last 25 is the whole effect.
		- Extrapolation line now self-consistent: predicted 14.6 min for 8,250 jobs, actual 14.4 for 8,140.
**2026-09-12 — Qc analysis
	-`cl_zigzag` and the low-Re oscillation.** Found while inspecting `wandering_cd` plots: CL and CD oscillate period-2 at the alpha grid spacing on many Re = 1e5 polars. Added `zigzag()` — `mean|d2| / (2·mean|d1|)`, scale-free, 0 for a line and 1.0 for a pure sawtooth — **evaluated only on evenly-spaced triples**, because dropouts alone score 0.21 on a straight line with 14/41 points missing, and dropouts co-occur with the suspected oscillation. Population medians: **0.253 at 1e5, 0.105 / 0.065 / 0.045, 0.030 at 1e7.** No bimodality (third metric in a row — `te_gap`, `valley_depth`, `cl_zigzag`), but high Re supplies an empirical null: undisputed polars score 0.02–0.05, so a 1e5 group at 0.47 is 10–20× a clean measurement rather than being judged against an invented cut.
	**Geometry exonerated:** 357 airfoils are smooth at 1e7 (< 0.05) and sawtooth at 1e5 (> 0.3); exactly 1 of 1,554 sawtooths at 1e7. Monotone decay with Re on the same file, same panels, same keystrokes.
	**Cold-start test** (one XFOIL process per alpha, no warm start) on the six worst at 1e5: zigzag 0.93–1.02 → 0.62–0.95, ~20% reduction, still 15–30× the high-Re null. **The oscillation is an XFOIL property at low Re, not a sweep artifact.** Consistent with laminar-separation-bubble reattachment being hypersensitive to incidence and resolved onto discrete panel nodes. Session K's protocol is not implicated; **no regeneration.**
	-Data card: `cl_zigzag` ships as a per-group reliability column with the high-Re distribution as the published null. M3 loader can filter or weight on it. **This is the column that matters most for M3** — the oscillation is deterministic, so a flexible model will fit it and validation split from the same sweeps will not reveal the error.
	-Open for M4: cold start appeared to converge _better_ than marching on 2 of the 6 severe cases (18→26, 27→32 of 41). If that holds on the subpopulation, a Re-dependent protocol is worth testing. Not an M2 change.
2026-09-13 Data card
	-Data card completed. 
	-M2 finished
2026-09-14: M3 start
	**1. Geometry = Kulfan CST, 18 numbers, via AeroSandbox.** The CST-vs-NeuralFoil question collapses: NeuralFoil's own input *is* 8-per-side CST plus the leading-edge modification and TE thickness — 18 parameters. `from aerosandbox.geometry.airfoil.airfoil_families import get_kulfan_parameters, get_kulfan_coordinates`. One representation for everything, and the NeuralFoil benchmark becomes apples-to-apples on inputs. Raw or resampled coordinates: not in v1.
	**2. Split = 5 folds grouped by airfoil, seeded, frozen to disk — and committed.** `configs/m3_folds_v1.csv` with `(airfoil, fold)`, next to `configs/airfoils_m2.txt`. `data/` is gitignored and regenerable; the fold file is the one data artifact that must *not* be — it's the reproducibility anchor for every M3 number, and 1,628 rows costs nothing. GBM, MLP and NeuralFoil are all scored on the same test airfoils, or the comparison means nothing. Known residual leak: near-duplicate geometries (`naca0012`, `n0012`, …) can straddle folds. Not fixed this week — *measured* in week 3 and stated in the write-up.
	**3. Rows = converged only. Targets = cl, log10(cd), cm.** cd spans more than an order of magnitude; a linear-cd model spends its capacity on the drag bucket at low Re and gets the polar's floor wrong at high Re. Train on the log, report on cd in original units. No training on NaN rows, no imputation.
	**4. Inputs = 18 CST + log10(Re) + α.** Twenty features. No engineered thickness or camber yet — a GBM can find them; add only if week-3 error analysis says so.
	**5. Metrics = MAE (Mean Absolute Error) and RMSE (root Mean Squared error) per target, per Re and overall — with a floor.** Floor = per-(Re, α) mean over the training airfoils. A GBM number without that floor tells nobody whether geometry was learned. R² goes in the table but never leads.
	**6. `cl_zigzag`: don't filter yet, stratify — using the card's own threshold as the named bin.** Data card §8 suggests `oscillating = cl_zigzag > 0.148` (the high-Re 99th percentile) and leaves the choice to the consumer. So: report held-out error by Re, by `cl_zigzag` quintile, *and* above/below 0.148, plus by `converged_via` (`march` vs `cold_retry` — §7.5 says the retry label is a protocol property; this table says whether those rows are noisier). Whether to weight or drop is a week-2 decision made from that table, against the card's threshold, not from intuition.
	**7. Out of scope for week 1, written down so they stop nagging:** BL-state outputs (the coefficient route is what the M2 schema is — settled); hyperparameter search; leave-one-Re-out; MLflow/DVC (M4); any change to the geometry representation.
	**7a. The convergence classifier — deferred, not dismissed.** Data card §8 says *use the failures*, and it's right: the M3 definition of done is Cl/Cd/Cm, but a LightGBM binary on `converged` is the same pipeline with a different target and all 333,740 rows, and it's the honest answer to NeuralFoil's `analysis_confidence`. Week-3 candidate if you're ahead. One subtlety the card already flags for it: in a `timed_out` sweep, unconverged rows above the hang are *unattempted*, not failed — they must be masked or labelled separately, or the classifier learns the timeout.