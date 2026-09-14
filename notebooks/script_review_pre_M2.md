# Script review, pre-M2
**Reviewed:** `src/airfoil_surrogate/xfoil.py` (560 lines), `scripts/run_batch_m1.py`, `scripts/run_m1.py`, `scripts/alpha_ceiling.py`, `valley_depth.py`
**Not reviewed:** `panel_study.py` — uploaded at 0 bytes
**Purpose:** close the Session I open item *"Read `src/airfoil_surrogate/xfoil.py` properly. Needs to be fully understood before M2 adds parallelism to it."* Parallelism went in at Session L; this read is overdue.

---

## A. Blocking — fix before Friday's launch

### A1. `alpha_ceiling.py` groups by airfoil, not by (airfoil, Re)

```python
for name, d in df.groupby("airfoil"):     # line ~118
byA = df.groupby("alpha").converged.mean()
```

At M1 this was correct because there was one Re. At M2 each group will contain **five polars concatenated and sorted by alpha** — five values at every α. `argmax(CL)` then returns a peak from whichever Re happens to be highest, `valley_depth` sees five interleaved curves as one violently non-monotone curve and fires on nearly everything, and `slope_linear` fits across all five at once.

It will not raise. It will print a full, plausible, wrong table.

**Fix:** `groupby(["airfoil", "re"])` everywhere, and the same key in `qc_polars.py`. This is the single easiest way to produce a confidently wrong data card.

### A2. Errored jobs vanish from the CSV entirely

`run_polar` promises one row per requested alpha and keeps it. `run_batch_m1.py` breaks that promise one level up:

```python
if res is None or res["error"]:
    errors.append(...)
    continue          # <- all 41 rows for this (airfoil, Re) are gone
```

The row-count gate catches the mismatch and returns 1 — but the CSV has already been written, and it is short by a whole number of jobs with nothing in the file to say which. A downstream `groupby` then silently omits those airfoils, and the exclusion manifest will not reconcile against the data.

**Fix:** emit 41 placeholder rows with `converged=False` and an `error` column. The count stays invariant, the failure lives in the data rather than in the console scrollback, and QC can filter on it.

### A3. Per-job retry cost is unbounded, and low Re is exactly where it explodes

`CASE_TIMEOUT_S = 10` bounds the main sweep. Nothing bounds the retry cascade. `_failure_runs` bounds it *per run* (one attempt, break on failure), but a sweep can contain many runs:

| scenario | retry attempts | wall at `RETRY_TIMEOUT_S=15` |
|---|---|---|
| Session L average | ~1.5 per job | ~2 s |
| alternating failures, worst case | 21 | **315 s** |

Session L's numbers were measured at Re = 1×10⁶ with 91% convergence. Scattered isolated failures are precisely what increases as Re drops — and every one of them opens a new contiguous run, hence a new retry.

Also backwards: **`RETRY_TIMEOUT_S = 15.0` is larger than `CASE_TIMEOUT_S = 10.0`.** A single cold-start alpha is granted more time than a 41-alpha sweep. Median full sweep at N=160 is 0.84 s, so one alpha is ~0.1–0.3 s including process startup. **Set it to 3 s** — still a 10× margin, and it cuts the pathological case from 315 s to 63 s.

**Fix:** `RETRY_TIMEOUT_S = 3.0`, plus a per-job retry budget (max attempts or max seconds) recorded in meta as `retry_budget_exhausted`. Without a bound, Friday's wall time is not predictable from Thursday's de-risk, and the straggler analysis from Session L stops being valid.

### A4. Meta is carefully assembled, then discarded

`run_polar` returns an excellent meta dict. `run_batch_m1.py` keeps five fields of it:

```python
"timed_out", "exit_code", "runtime_s", "name_sanitized", "mach"
```

Thrown away: `n_retry_attempted`, `n_retry_recovered`, `n_retry_timeouts`, `retry_runtime_s`, `iters`, `n_converged`, `n_requested`, `stderr_tail`, `xfoil_bin`, `geometry`, `comments_stripped`.

Consequences:
- The question *"does the retry still earn its place at Re = 1e5?"* is unanswerable from the output. Retry counts exist only as a printed batch total.
- `retry_runtime_s` is the measurement A3 needs, and it is not saved.
- `stderr_tail` is the only diagnostic for a hang, and it is dropped for exactly the jobs where it matters.

**Fix:** write a per-job sidecar, one row per (airfoil, Re), with the whole meta dict. That gives a clean three-file structure joined on `(airfoil, re)`:

| file | grain | contents |
|---|---|---|
| `rows.parquet` | per (airfoil, Re, α) | what XFOIL returned |
| `meta.parquet` | per (airfoil, Re) | how it was obtained |
| `qc.parquet` | per (airfoil, Re) | judgments — `qc_polars.py` |

That is the same measurement/judgment split already agreed, extended one step. ~10 lines in `run_batch`.

---

## B. Two numbers in `NOTES.md` need correcting

### B1. The M2 time extrapolation is 5× optimistic

Last print of `run_batch_m1.py`:

```python
print(f"per job {per_job:.2f}s wall  ->  1650 jobs (1650 x 5 Re) "
      f"in {per_job*1650/60:.1f} min at this worker count")
```

The label contradicts the arithmetic. 1,650 airfoils × 5 Re is **8,250 jobs**, not 1,650.

```
per_job = 33.3 / 100          = 0.333 s
printed : 0.333 x 1650 / 60   =  9.2 min   <- this is the figure in NOTES.md
actual  : 0.333 x 8250 / 60   = 45.8 min
at the straggler-corrected 9.2 job/s: 8250 / 9.2 / 60 = 14.9 min
```

Session L's "9.2-minute extrapolation for M2" came from this line. **Budget 15–45 minutes on Friday, not 9.** Not a crisis, but it is the number the schedule is built on, and A3 can push it further.

### B2. The 100-airfoil sample was alphabetical, not arbitrary

```python
dats = sorted(args.raw_dir.glob("*.dat"))
if args.limit:
    dats = dats[:args.limit]
```

`--limit 100` takes the alphabetically **first** 100 UIUC files, not a random draw. The comment in the source says "deterministic", which is true and was the point — but `NOTES.md` then describes them as *"100 arbitrary UIUC airfoils"* and quotes their statistics as the population numbers for the data card.

Consistent with this: both airfoils named from that run — `2032c` and `ag47c03` — sit at the very start of an alphabetical listing. The first hundred UIUC files are numeric designations followed by the `a*`/`ag*` block, which is heavily Drela/Althaus low-Re glider and model sections. That is a family, not a sample.

**So `91.1% convergence`, `41% retry hit rate`, and `1 hang in 100` describe a thin low-Re subpopulation.** They may well be optimistic at high thickness and pessimistic at high Re.

**Fix:** add `--sample N --seed S` for a random draw, and re-run the de-risk on a random 100. It is two minutes of compute and it protects a headline number in the data card. Until then, do not quote those figures as population statistics.

---

## C. Undocumented dataset parameters

Both of these are free parameters of the dataset that nobody has decided on purpose.

### C1. `iters = 200`

`build_keystrokes` emits `ITER 200`; the default lives in `run_polar`'s signature. XFOIL's own default is 10, so this is a deliberate and sensible choice — but it appears **nowhere in `NOTES.md`**, it is not in the CSV, and it directly affects the convergence label that M3's confidence head will train on. A dataset generated at ITER 200 is not the same dataset as one at ITER 10.

### C2. `Ncrit` is never set

Grep of the notes: zero occurrences. It is not in `build_keystrokes` either, so every run has used XFOIL's default **Ncrit = 9** implicitly. That is the standard "average wind tunnel" value and a fine choice — but at low Reynolds number, transition modelling is a first-order effect on CD, and Re = 1e5 is now in the grid. NeuralFoil treats Ncrit as an input axis; you are fixing it, which is legitimate and cheaper, but it has to be a stated decision.

**Fix:** set both explicitly in the keystrokes (`VPAR` → `N 9` for Ncrit), record both in meta, and give each a line in the data card.

### C3. `preflight` does not exercise the paneling block

Every one of the 8,250 production jobs runs `LOAD af.dat` → `PPAR / N 160 / blank / blank / PANE`. `run_batch_m1.py` calls `preflight(xfoil_bin=xfoil_bin)` with no `n_panels`, so the gate runs bare `NACA 0012` with **no `_pane_block` at all**.

The notes call `_pane_block` the thing everything rides on. It is the one part of the keystroke sequence the preflight does not touch.

The preflight docstring also still says:

> the 0.5580 reference was measured at XFOIL's default paneling. Passing n_panels here will shift CL by roughly the tolerance or more

which contradicts Session K's finding that 0.5580 *is* the N=160 value exactly.

**Fix:** call `preflight(xfoil_bin, n_panels=160)`. Run it both ways once and compare — if CL matches, the docstring is stale and the gate gets stronger for free. If it does not match, that is a finding worth far more than the five seconds it costs, and you want it on Tuesday rather than in Friday's output.

---

## D. Hygiene

| | item |
|---|---|
| D1 | `run_m1.py` duplicates `resolve_xfoil_bin`, the alpha construction, and the CSV writer. Its alpha grid uses `amax + step` where the batch uses the safer `amax + 0.5*step`. Both give 41 points today; only one is robust to float accumulation. **Retire `run_m1.py`** or make it a thin call into the batch. |
| D2 | `run_batch_m1.py` is the M2 driver with M1 in its name, and its own usage docstring calls it `scripts/run_batch.py`. Rename before it generates the dataset the data card points at. |
| D3 | `valley_depth.py` has no `import numpy as np` — not runnable standalone. It belongs inside `qc_polars.py`, not as a loose file. |
| D4 | `alpha_ceiling.py` still carries the broken `recovery` detector (`running_min = cl[0]`, never fires) and the `cd_drops` check that counts normal camber. Both are known-dead. Delete them from that file rather than leaving two versions of the truth in the repo. |
| D5 | `run_polar`'s `timeout_s` default is 90.0, `run_m1.py` passes 120, `run_batch` passes 10. Three values for one decided parameter. Make the default match the decision or make it required. |

### D6. `stalled` will over-report at low Re

```python
stalled = i_peak < len(a) - 1
```

This calls an airfoil "stalled in range" whenever the CL peak is not the last *converged* point. If the top of the sweep fails to converge — which is exactly what happens more often as Re falls — a truncated polar peaking at 10° gets counted as a captured stall.

The `63/96 airfoils peak before their last converged alpha` statistic is therefore an upper bound, and it will inflate at Re = 1e5. **Fix:** require the peak to be followed by a real decline, or require `a_max_conv` to be at or near `alpha_max`, and report the two counts separately.

---

## E. Correct — do not touch

Worth writing down so these do not get "cleaned up" later:

- **Determinism by construction.** `as_completed` yields in finish order; results are keyed and the CSV assembled by walking the original `jobs` list. This is what makes the serial/parallel byte-diff possible at all, and the comment says so. Any refactor that iterates `results` destroys the property silently.
- **`one_case` must not raise, and does not.** Catching at the worker boundary and returning the traceback as data is the right call — an exception there would otherwise surface only at `.result()`.
- **Exit code recorded but never used to decide success.** This build can die on the way out having written a complete polar.
- **`.get(k, nan)` over `hit[k]`** in the row assembly, guarding the never-raise-on-success contract against a 7-column polar from another build.
- **`_aseq` raising on a non-uniform segment.** The alternative failure mode — XFOIL computing alphas the parser never looks up, giving 100% non-convergence with exit code 0 — is exactly the kind of silent wrongness that is expensive to find later.
- **`_failure_runs` break semantics**, and the `2032c` consequence (the retry never reaches the far end of a long failure block) is understood and documented rather than accidental.
- **Polar file, not stdout, as the source of truth**, with absent alphas as the convergence label.

---

## Schedule impact

Nothing here moves M2 off Sep 13. It reallocates Tuesday and Wednesday.

- **Tue:** A1–A4 and C3 are the work. Roughly two hours, all of it small and local.
- **Wed:** `qc_polars.py`, built with `(airfoil, re)` as the key from the first line, and D6 handled.
- **Thu:** unchanged — pin the config (now including `iters` and `Ncrit` explicitly), then the Re de-risk. Add **retry attempts per job at each Re** to what that run reports; it is the measurement A3 needs.
- **Fri:** budget 15–45 min of generation, not 9.
