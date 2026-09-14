# M2 — Dataset v1: the week it lands
**Window:** Mon 7 Sep → Sun 13 Sep 2026
**Milestone due:** Sun 13 Sep (slipped from Sep 6 on purpose, declared Aug 24)
**Goal:** ~1,650 UIUC airfoils × 5 Re × α ∈ [−5, 15] → Parquet with convergence flags, a QC pass over it, and a data card. Then stop.
**Format:** ACTION → EXPECTED RESULT. Do not proceed past a failed gate.

> **Revision 2**, after reading `NOTES.md`. Revision 1 was written from the chat record and got three things wrong: it treated the panel count as open (it is decided), proposed a 15 s timeout (Session L says 10 s), and carried a minimum-point-count exclusion that Session K retracted. It also missed the biggest open item entirely. Corrections below.

---

## Closed. Do not reopen these.

| Decision | Value | Authority |
|---|---|---|
| Panel count | **N = 160**, fixed, never varied within the dataset, never a retry lever | Session K — full 4-level study |
| Preflight reference | **CL 0.5580 is the N=160 value exactly** — still valid, no re-measurement | Session K |
| Sweep protocol | Outward from 0, `INIT` between directions | Session K: 65.4% → 76.1% |
| Cold retry | Keep, with cap. It corrects **labels**, not truth | Sessions K, L |
| Alpha range | [−5, 15], no global cap; `post_stall` derived at load | Aug 24 |
| Concurrency | `ThreadPoolExecutor`, 20 workers, `submit`+`as_completed` | Session L |
| Min point count | **WITHDRAWN** — the B737 sections were killed by sweep direction, not digitisation | Session K retraction |
| Thickness floor / ceiling | 4% / ~30% — the ceiling is the *only* defense against mode 3 fiction | Sessions J, K |

Phase 0 is genuinely complete. This week is generation, analysis and writing, not debugging.

---

## The thing neither of us had flagged

**Every number in `NOTES.md` was measured at Re = 1×10⁶.** Convergence 91.1%, retry hit rate 41%, one hang in 100, median sweep 0.84 s, the residual clustering at α = 14.5–15.0 — all single-Re. M2 multiplies that by five Reynolds numbers, and **not one of them has ever been run.**

Reynolds number is now the last unexercised axis in the project, exactly as parallelism was two weeks ago. It gets the same treatment: a bounded de-risk run before the full launch, not a discovery during it.

The specific risk is the low end. XFOIL's integral BL formulation degrades where laminar separation bubbles dominate, and that is a Re effect, not a geometry effect. If Re = 1×10⁵ converges at 60% rather than 91%, that is not a defect — but it is a fact the data card has to state per-Re, and it may move the grid.

**Also missing: `Ncrit` appears nowhere in the notes.** You are running the XFOIL default of 9 implicitly. That is a defensible choice — it is the standard "average wind tunnel" value — but it is a free parameter of the dataset and it belongs in the data card as an explicit decision, not an inherited default. NeuralFoil treats it as an input axis; you are fixing it. Say so on purpose.

---

## Session 0 — Cold start
**Tue 8 Sep · 30 min · do not extend**

- [x] `git log --oneline -15`, `git status`, `git tag` → last commit known, working tree clean
- [x] `ls -la data/processed/` → establish whether the Aug 25 run left output. If it did, it is a smoke test, not M2 — it predates the `valley_depth` correction.
- [x] Run `preflight` → **CL 0.5580 @ α=5**, no window, no SIGFPE

**GATE:** preflight failing after ten days idle is a WSL / PATH / uv problem, not a code problem. Fix only that tonight. Much better Tuesday than Friday.

---

## Session 1 — Read `src/airfoil_surrogate/xfoil.py`
**Tue 8 Sep · ~1 h · this is your handwritten note, and it is overdue**

Session I logged it as an open item: *"Claude wrote the plumbing and the prepare-callback restructure; the parser and keystroke template are mine. Needs to be fully understood before M2 adds parallelism to it."*

Parallelism went in at Session L. The read never happened. You are about to run 8,000 jobs through a file you have not fully audited, and the outputs become M3's training data.

- [x] Read it end to end. Not skim — read.
- [x] Trace one job by hand: `run_m1` → `run_polar_from_dat` → `run_polar` → `build_keystrokes` → `invoke` → parser → row dict
- [x] Confirm the sweep partition is where you put it and does what Session K measured
- [x] Confirm `_failure_runs` walks contiguous runs, and find where the >50%-failed cap is enforced — **or discover that it isn't**
- [x] Two five-minute debts from Session I, pay them now: the `te_gap` NaN in `scripts/audit_uiuc.py`, and the debug flag on `run_polar` so I4 exercises the real kill path instead of duplicating it

**GATE:** you can explain every line to someone else. If you can't, that line gets read again before Friday.

---

## Session 2 — `scripts/qc_polars.py`
**Wed 9 Sep · ~1.5 h**

Written and validated against the 100-airfoil set, where you already know the answers, before it ever sees 300,000 rows.

One row per `(airfoil, re)`:

| column | definition |
|---|---|
| `n_converged` | converged rows in group |
| `cl_max`, `a_clmax` | max CL and where |
| `valley_depth` | `max( min(left_running_max, right_running_max) − cl )` |
| `slope_linear` | dCL/dα over the linear range |
| `alpha_cd_min` | α at minimum CD |
| `cd_unimodal` | ≤ 1 sign change in `diff(cd)` |

`xfoil.py` records measurements. This file records judgments. The loader applies thresholds. No threshold value is ever baked into generated data.

**GATE — numbers you already have:**
- `fx79w660a` → `valley_depth` ≈ **0.1545**; every other M1 airfoil ≤ **0.010**
- `slope_linear` median ≈ **0.110/deg**
- `alpha_cd_min` **positive** for cambered sections: b737a/b737c +3.0, b737d +2.0, clarky/drgnfly +1.0
- `post_stall` ≈ **8.1%** of converged rows

If `valley_depth` fires on more than a couple of the 100, the implementation is wrong before the threshold is.

---

## Session 3 — Pin the config, then de-risk Re
**Thu 10 Sep · ~1.5 h · this session is what protects Friday**

**Decisions, each one line in `NOTES.md` with a reason:**

- [x] **The 5 Reynolds numbers.** Suggestion: **1e5, 3e5, 1e6, 3e6, 1e7** — half-decade log spacing over two decades, covering RC/UAV through GA/regional, which is where your stated application lives. Keeping 1e6 in the grid matters for a second reason: every baseline number in `NOTES.md` stays directly comparable.
- [x] **Mach.** Confirm fixed at 0 and say so. It is already a column; make it a documented decision rather than a default.
- [x] **Ncrit = 9**, explicit, with the one-line justification.
- [x] **Timeout = 10 s**, per Session L — the timeout is a *scheduling* parameter, since every hang holds a worker slot for its full duration. Session K's "consider 30 s" is superseded. **Verify first:** what is the max `runtime_s` among *converged* sweeps in the 4,100-row set? If any successful sweep exceeded 10 s, that cut silently discards real data and the number moves.
- [x] **Retry cap.** Skip cold retry for any sweep >50% failed. Also record the `2032c` behaviour: the retry by design never reaches the far end of a long failure block.
- [x] **The manifest.** Apply the exclusions — 4 multi-element (30p-30n, cap21c, k2, raf6prop_sm), 1 open contour (naca1), thickness <4% and >30% — and write out the actual airfoil list with a count and a per-exclusion reason. That file is a data card artifact, not a scratch variable.

**Then the Re de-risk, and do not skip it:**

- [x] 20 airfoils (M1 set — you know their polars cold) × **all 5 Re** × full α sweep. A couple of minutes at 20 workers.
- [x] **Convergence rate per Re.** Expect the low end to be worse. How much worse is the number you need.
- [x] Sanity at each Re: does `slope_linear` still sit near 0.110? Slope is nearly Re-independent in attached flow, so a slope that drifts with Re is a red flag, not physics.
- [x] Does `alpha_cd_min` move sensibly with Re? Does CD_min rise as Re falls? It should.
- [x] Any new hangs at low Re?

**GATE:** if Re = 1e5 converges below ~50%, decide *now* whether to keep it and document the gap or replace it with 2e5. Do not decide that at midnight on Sunday with 300,000 rows already written.

---

## Session 4 — Generate
**Fri 11 Sep (day off) · ~2–3 h of clock, most of it not yours**

- [x] **Smoke: 50 airfoils × 5 Re, full production config.** Confirms the Re loop, the Parquet writer, the schema.
- [x] Run `qc_polars.py` on the smoke output → executes end to end on real multi-Re data
- [x] **Launch.** ~8,250 sweeps. Session L's true throughput was tracking ~9.2 job/s before one straggler; the 3.00 job/s headline is pessimistic. Budget 30–60 min and go do something else.
- [x] **Watch for the straggler tail at scale** — Session L's open question. With hangs spread across 8,250 jobs rather than bunched at the end, does the tail still show? Note the answer either way.
- [x] **Hygiene, Session L baseline:** `pgrep xfoil` empty; `/tmp` with **zero entries matching `tmp????????`**. The pattern is the check, not the count.
- [x] Row count, wall time, file size, hang count → `NOTES.md`

**GATE:** any surprise in the smoke output's schema stops the launch. Regenerating costs 45 minutes; finding a schema defect at M3 costs a week.

---

## Session 5 — QC at population scale
**Sat 12 Sep · ~1.5 h · the interesting one**

You have reasoned about 20 hand-picked pathological airfoils, then 100 arbitrary ones at one Re. Now it is ~1,650 across five Re, and every threshold is up for revision — which is exactly why QC was kept out of the driver.

- [ ] Convergence overall, **and broken out by Re** — the first real per-Re numbers
- [ ] `valley_depth` histogram across ~1,650. **Is 0.05 still the cut?** It came from a sample of 17. Look at the distribution before you keep it.
- [ ] Excluded airfoils with per-airfoil reason
- [ ] `slope_linear` distribution vs 0.110, now with real statistical weight
- [ ] `cd_unimodal` failure rate — eyeball five failures
- [ ] `post_stall` fraction, and how it moves with Re
- [ ] **Do hangs correlate with anything** — thickness, point count, camber? Session L's question, now with enough hangs to answer it. If yes, that is a cheap pre-filter for later. If no, the timeout is the only defense and the data card says so.
- [ ] Retry hit rate at scale vs the 41% seen on the 100

Surprises here earn a paragraph in the data card, not a fix. You are documenting a dataset's known gaps, not producing a clean one.

---

## Session 6 — Data card, then stop
**Sun 13 Sep · ~1–1.5 h · the calm hour this was all saved for**

- [ ] **Schema** — every column, units, and whether it is a measurement or a judgment
- [ ] **Provenance** — UIUC (1,665 files, date pulled); XFOIL 6.99 double-precision source build (`-fdefault-real-8 -std=legacy`), *not* the apt binary; **N=160**; **Ncrit=9**; **Mach=0**; the 5 Re; α ∈ [−5,15] step 0.5; sweep protocol `ASEQ 0 15` → `INIT` → `ASEQ -0.5 -5`; retry protocol and cap
- [ ] **Exclusions** — the manifest, with the count and reason per class, *and the retraction*: point count was proposed on Session J evidence and withdrawn at Session K. Documenting a withdrawn criterion is more credible than never mentioning it.
- [ ] **Known gaps** — the four failure modes; deep-stall false convergence (Session I, mode 3); path-dependent convergence labels and how the outward sweep mitigates them; that the retry recovers labels and not truth (fx79w660a @ −3.5); the `2032c` far-end blind spot; hang rate; per-Re convergence
- [ ] **The alpha-ceiling paragraph**, already written Aug 24 — paste it
- [ ] **Panel truncation, stated honestly** — no plateau was reached; median CL spread across N is 0.0017, 0.07% of the CL range, an order of magnitude below any surrogate's own error. The dataset defines a solver configuration, not truth.
- [ ] Commit, tag `m2`, `git push --follow-tags`, verify in the browser

**M2 DONE.**

---

## The rule, unchanged

> Not signed off by **Sun Sep 13** → do not slide again. Cut permanently to **3 Reynolds numbers** and ship.

M3 is **Sun Oct 4**, hard, three weeks, and the load-bearing checkpoint.

---

## Three M3 decisions to let run in the background

Not this week's work — but you have unattended generation time on Friday.

**Group the held-out split by airfoil, not by row.** 41 α of the same section straddling a random split gives a beautiful, meaningless R². The single most likely way to quietly invalidate M3.

**Geometry canonicalization.** Both answers now in hand: Kulfan CST (classical) and NeuralFoil's 18-dim vector (learned, §III). Pick at the start of M3, not the middle. Session L's note applies — a pure-Python CST transform over 1,650 airfoils wants *processes*, not threads.

**Coefficients or BL state?** Session D's open question. NeuralFoil predicts ~198 outputs — θ/H/ue_vinf at 32 stations × 2 surfaces — and Cp falls out free as 1−(ue/vinf)². Your dataset currently stores coefficients plus `top_xtr`/`bot_xtr`. If you ever want the BL route, the generation run is where that data would have to come from. Worth ten minutes of thought **before Friday**, because it is the one M3 decision that could retroactively require regenerating.

MLOps specialization starts **Oct 5**, not now.
