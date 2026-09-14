# M1 — XFOIL Driver Checklist
**Window:** Mon 17 Aug → Sun 23 Aug 2026
**Milestone due:** Sun 30 Aug (you are running ~1 week ahead; this week aims to land it early)
**Goal:** A Python driver that turns *20 airfoils × 1 Reynolds number × alpha sweep* into a CSV, and survives non-convergence, garbage input, and hangs without a human watching.
**Format:** ACTION → EXPECTED RESULT. Do not proceed past a failed gate.

---

## Carried forward from M0

Three things from last week that change how this week is built:

1. **You have two XFOIL binaries.** The apt one (`/usr/bin/xfoil`, 6.99) SIGFPEs on `ALFA` and produces nothing on `ASEQ`. The source build (`~/src/XFOIL_compilation/bin/xfoil`, double precision) passes both. Session E resolves this permanently, because a driver that silently picks up the wrong binary is a week of confusion.
2. **`GFORTRAN_UNBUFFERED_ALL=y` goes in the driver's environment.** Piped stdout block-buffers; a crash then loses everything in the buffer and it looks exactly like non-convergence.
3. **M1 is the highest-risk milestone in the plan and has nothing to do with ML.** The risk is not "can XFOIL compute a polar" — you proved that on day three. The risk is silent, plausible-looking bad data flowing into M2.

---

## Design decisions, decided up front

You'll implement these Wed–Thu. Reasoning here so the sessions stay short.

**1. Read results from a PACC polar file, not from stdout.**
XFOIL's `PACC` (polar accumulation) writes a clean fixed-width table: `alpha CL CD CDp CM Top_Xtr Bot_Xtr`. Scraping the iteration trace off stdout means parsing convergence history and guessing which line is final. The polar file has one row per *converged* alpha and nothing else. It also sidesteps the buffering trap entirely — though keep the env var anyway, it's free.

**2. Non-converged cases are absent from the polar file. That absence is your label.**
Requested alpha grid minus alphas present in the file = the non-converged set. Emit a row for every requested alpha with `converged=False` where missing. **Never** drop a case silently — the plan's risk #3, and NeuralFoil trains a confidence head on exactly this signal.

**3. One XFOIL process per (airfoil, Reynolds), not per alpha. Sweep outward from 0.**
`ASEQ` warm-starts each alpha from the previous solution, which is both faster and *more* convergent than cold-starting every point. But warm-starting from a stalled solution poisons what follows, so: `ASEQ 0 15` → `INIT` → `ASEQ -0.5 -5`. Record the sweep direction as a column; it makes the data honest about being mildly path-dependent.

**4. The binary path is configuration, not `$PATH`.**
Absolute path in a config file, overridable by `XFOIL_BIN`. `$PATH` is invisible state that differs between your shell, a cron job, and a worker process.

**5. Every case runs in its own temp directory, with the .dat copied in as `af.dat`.**
XFOIL writes scratch files to the current directory — 24 parallel workers in one directory will collide at M2. Short filename because XFOIL's `LOAD` reads a fixed-width string and chokes on long paths and spaces.

**6. The driver preflights before every batch.**
NACA 0012, Re=1e6, α=5° → CL must be 0.5580 ± 0.002. If it isn't, abort the whole run. Same logic as not launching on a failed instrument check: a batch that starts wrong produces 800 rows of plausible garbage.

---

## Session E — Binary hygiene and getting the data
**Mon 17 Aug · ~1 h · mostly waiting on a download**

- [x] **E1.** See what you actually have
  ```bash
  which -a xfoil
  ls -la ~/src/XFOIL_compilation/bin/xfoil
  ```
  → **EXPECT:** likely `/usr/bin/xfoil` from apt, plus the source binary in the build tree

- [x] **E2.** Remove the broken one
  ```bash
  sudo apt remove xfoil
  which -a xfoil
  ```
  → **EXPECT:** no output from `which`
  > Deliberate. With no `xfoil` on `$PATH`, anything that forgets to use the configured path fails loudly instead of quietly returning bad numbers. Leave the source binary where it is — do **not** copy it elsewhere. It reads `osmap.dat` by a path relative to the build tree, and moving it is how you'd lose transition prediction without an error message.

- [x] **E3.** Record the path as config. Create `configs/paths.toml`:
  ```toml
  xfoil_bin = "/home/alopezor/src/XFOIL_compilation/bin/xfoil"
  ```
  → **EXPECT:** committed to the repo. `XFOIL_BIN` in the environment overrides it later.

- [x] **E4. GATE — the configured binary still passes M0's acceptance test**
  ```bash
  printf 'PLOP\nG\n\nNACA 0012\nOPER\nVISC 1e6\nASEQ 0 6 2\n\n\nQUIT\n' \
    | GFORTRAN_UNBUFFERED_ALL=y ~/src/XFOIL_compilation/bin/xfoil > /tmp/e4.txt 2>&1; echo "exit: $?"
  grep "a =" /tmp/e4.txt | awk '{print $3}' | sort -u
  ```
  → **EXPECT:** `0.000 2.000 4.000 6.000`, exit 0
  → **STOP if this fails.** Nothing else this week matters.

- [x] **E5.** Get the database
  ```bash
  cd ~/airfoil-surrogate/data/raw
  curl -O https://m-selig.ae.illinois.edu/ads/archives/coord_seligFmt.zip
  unzip -q coord_seligFmt.zip -d uiuc
  find uiuc -name '*.dat' | wc -l
  ```
  → **EXPECT:** roughly 1,600–1,650 files
  > **Good news that changes the plan slightly.** This archive is the *uniform Selig-format* export — upper trailing edge, around the leading edge, to the lower trailing edge, one point per line. The Lednicer-vs-Selig mess I warned you about lives in the per-letter A–Z listings, not here. That removes real work from M2. It does **not** remove format problems; see Session F.

- [x] **E6.** Look at three files with your own eyes. No code.
  ```bash
  cd uiuc && ls | head -20
  head -5 naca0012.dat clarky.dat fx76120.dat
  file naca0012.dat
  grep -c '^#' *.dat | grep -v ':0' | head
  ```
  → **EXPECT:** name on line 1, coordinate pairs after; `file` reports CRLF line terminators; a handful of files contain `#` comment lines
  > Three things to notice now rather than debug in November: **CRLF** endings (Python's default text mode handles them, `float()` on a `\r`-suffixed token does not, if you ever split by hand), **`#` comments can appear anywhere** in a file, and point counts vary per file.

- [x] **E7.** `NOTES.md`: file count, where the data landed, the binary decision.

---

## Session F — Audit the data before parsing it
**Tue 18 Aug · ~1 h**

The deliverable is a *description of the data*, not a parser. An hour here is the cheapest hour in the week.

- [x] **F1.** Write `scripts/audit_uiuc.py`. For every `.dat` file, report:
  - filename, name line (line 1)
  - number of coordinate points
  - min/max x, min/max y
  - is x normalized to roughly [0, 1]?
  - does the sequence start near x=1 (Selig ordering) or near x=0?
  - count of `#` comment lines
  - any duplicate consecutive points
  - does line 1 parse as two numbers? (a Lednicer point-count header that slipped through)
  - **does the name line start with `T` or `F`?**

- [x] **F2.** Write it to `data/processed/uiuc_audit.csv` and print a summary.
  → **EXPECT:** a number you can say out loud — e.g. "1,647 files, 1,63x clean, 11 with comments, 4 with duplicate points, 6 starting with T or F"

- [x] **F3. Read the T/F finding.** From the XFOIL docs, quoted on the UIUC site: some Fortran builds interpret an airfoil name beginning with `T` or `F` as a *logical variable*, which defeats `LOAD`'s name detection and produces **a bogus airfoil shape with no error message**. `fx76120.dat` is the site's own example. Prefixing the name with `_` fixes it.
  > This is the single most valuable thing in this week's checklist. It is a silent geometry-corruption path that would put wrong labels on real coordinates, survive every sanity check you'd think to run, and show up in October as "the model fits badly on Wortmann sections." Your driver will sanitize the name line when it copies the file into the temp directory.

- [x] **F4.** From the clean files, pick 20 for M1 and write them to `configs/airfoils_m1.txt`. Span the space deliberately: a symmetric section (naca0012), thin and thick, high and low camber, a reflexed/flying-wing section, a low-Re model section, a transonic section, a wind-turbine section. You know this catalog better than any dataset heuristic would.

- [x] **F5.** `NOTES.md`: the audit numbers, the T/F list, your 20.

---

## Session G — Drive XFOIL by hand, once
**Wed 19 Aug · ~1 h**

Type it before you script it. Same reason you read `compile.sh` before running it.

- [x] **G1.** Interactive run on a real UIUC file:
  ```bash
  cd /tmp && mkdir -p g1 && cd g1
  cp ~/airfoil-surrogate/data/raw/uiuc/coord_seligFmt/clarky.dat af.dat
  ~/src/XFOIL_compilation/bin/xfoil
  ```
  Then, at the `XFOIL c>` prompt:
  ```
  PLOP
  G

  LOAD af.dat
  PANE
  OPER
  VISC 1e6
  ITER 200
  ```
  → **EXPECT:** `LOAD` echoes the airfoil name and point count; `PANE` re-panels
  > **`PANE` matters.** XFOIL analyses the points as given, and UIUC files have wildly varying point counts and spacing. `PANE` regenerates a standard ~160-panel distribution with proper leading-edge clustering. Skipping it means your "labels" partly encode each file's digitization quality rather than its shape.
  > **`ITER 200` matters.** The default iteration limit is 10. Many perfectly convergent cases need more, and you'd record them as failures.

- [x] **G2.** Turn on polar accumulation, still interactive:
  ```
  PACC
  polar.txt

  ASEQ 0 12 2
  ```
  (After `PACC`, the first prompt is the polar save file; the second, blank, declines the dump file.)
  → **EXPECT:** each alpha converges and gets appended

- [x] **G3.** Close it out: `PACC` again to stop accumulating, blank line, `QUIT`. Then:
  ```bash
  cat polar.txt
  ```
  → **EXPECT:** ~12 header lines naming the airfoil, Re, Mach, Ncrit — then rows of `alpha CL CD CDp CM Top_Xtr Bot_Xtr`

- [x] **G4. GATE — reference truth through the same path.** Repeat non-interactively with the internally generated NACA 0012 (no `LOAD`, no `PANE`):
  ```bash
  printf 'PLOP\nG\n\nNACA 0012\nOPER\nVISC 1e6\nITER 200\nPACC\nref.txt\n\nASEQ 0 6 1\n\n\nQUIT\n' \
    | GFORTRAN_UNBUFFERED_ALL=y ~/src/XFOIL_compilation/bin/xfoil > /dev/null 2>&1
  cat ref.txt
  ```
  → **EXPECT:** CL at α=5° is **0.5580**, CD ≈ 0.00848
  → **STOP if not.** This exact keystroke sequence becomes the driver's preflight, so it has to be right here.

- [x] **G5.** Save the working keystroke sequence as a template in the repo (`src/airfoil_surrogate/xfoil_template.txt` or a module constant) and note in `NOTES.md` what each line does. Blank lines are significant — count them.

---

## Session H — The driver
**Thu 20 Aug · ~1 h · the one session that needs contiguous focus**

- [x] **H1.** Draft `src/airfoil_surrogate/xfoil.py`:
  ```python
  def run_polar(dat_path, re, alphas, *, xfoil_bin, mach=0.0,
                iters=200, timeout_s=90) -> tuple[list[dict], dict]:
      """Returns (rows, meta). One row per requested alpha, converged or not."""
  ```
  The body, in order:
  1. `tempfile.TemporaryDirectory()` as cwd
  2. copy the .dat in as `af.dat`, **sanitizing line 1** (prefix `_` if it starts with T or F; strip `#` comment lines)
  3. build the keystroke string from the Session G template
  4. `subprocess.run(..., input=..., cwd=tmp, env={**os.environ, "GFORTRAN_UNBUFFERED_ALL": "y"}, capture_output=True, text=True, timeout=timeout_s, start_new_session=True)`
  5. parse `polar.txt` if it exists; **ignore the exit code** — XFOIL can die on the way out having written everything correctly
  6. reindex onto the requested alpha grid; missing → `converged=False`, NaN coefficients
  7. return rows plus meta: runtime, exit code, timeout flag, sweep direction, stderr tail

- [x] **H2.** Timeout and kill. `subprocess.run`'s timeout kills the direct child; `start_new_session=True` plus `os.killpg(os.getpgid(proc.pid), SIGKILL)` on the `TimeoutExpired` path is the version that leaves nothing behind.
  > This is the one piece I offered to write outright, because process-group handling is fiddly and isn't what you're here to learn. Draft it, and either it works or you paste it to me and I'll fix it — but don't spend forty minutes on it.

- [x] **H3. GATE — reference truth via Python**
  ```bash
  uv run python -c "..."   # run_polar on naca0012.dat, Re=1e6, alphas 0..6
  ```
  → **EXPECT:** CL(5°) = 0.5580 ± 0.002, all 7 rows `converged=True`
  → Same number as G4, through the code path you'll actually use.

- [x] **H4.** `NOTES.md`.

---

## Session I — Break it on purpose
**Fri 21 Aug · ~1 h (more if this is your Friday off — but stop at the gate either way)**

M1's definition of done is "handles convergence failure and process hangs without human intervention." That is this session, and it's what separates a driver from a script.

- [x] **I1.** Garbage input: a .dat of random text → **EXPECT** all rows `converged=False`, no exception, no hang, useful message in meta

- [x] **I2.** Past stall: alphas 0 → 25 on a thin section → **EXPECT** converged rows up to somewhere in the teens, `converged=False` above, no crash

- [x] **I3.** The T/F bug: run `fx76120.dat` **with** and **without** name sanitization → **EXPECT** materially different CL. If they're identical, your build's name detection isn't affected — note that, it's a real finding either way.

- [x] **I4.** Force a hang: send a keystroke string with `QUIT` omitted → **EXPECT** `run_polar` returns after `timeout_s`, flagged as timeout. Then:
  ```bash
  pgrep -a xfoil
  ```
  → **EXPECT: no output.** An orphan XFOIL holding a CPU is how a 24-worker M2 run wedges overnight.

- [x] **I5.** Loop three cases, then check `ls /tmp | wc -l` before and after → **EXPECT** unchanged; no leaked temp directories.

- [x] **I6. GATE.** Every one of I1–I5 behaves as written, and in all cases the number of returned rows equals the number of requested alphas.

- [x] **I7.** `NOTES.md`: what broke, what you changed.

---

## Session J — M1
**Sat 22 Aug · ~2 h contiguous**

- [ ] **J1.** `scripts/run_m1.py` reading `configs/airfoils_m1.txt`:
  ```bash
  uv run scripts/run_m1.py --re 1e6 --alpha-min -5 --alpha-max 15 --alpha-step 0.5 \
      --out data/processed/m1_polars.csv
  ```
  Serial is fine — 20 airfoils is a couple of minutes. Parallelism is M2's problem.
  Columns: `airfoil, dat_file, re, mach, ncrit, alpha, cl, cd, cdp, cm, top_xtr, bot_xtr, converged, sweep, xfoil_exit, timed_out, runtime_s, run_id, timestamp`
  → **EXPECT:** 20 × 41 = **820 rows exactly**, converged or not

- [ ] **J2.** Preflight fires first (design decision 6) → **EXPECT** the run aborts if NACA 0012 doesn't return 0.5580

- [ ] **J3. GATE — physics, checked by you and not by a test suite.** From the CSV:
  - lift-curve slope in the linear range ≈ **0.1 per degree** (2π/rad = 0.11/deg, viscous pulls it under)
  - CL at α=0 is ~0 for symmetric sections, positive for cambered, negative for the reflexed one
  - minimum CD in the 0.005–0.012 band at Re=1e6
  - stall (CL rolls over) somewhere past ~10–14°
  - convergence rate above ~80% overall, with failures concentrated at the alpha extremes
  → **STOP and investigate anything that violates your intuition here.** This check is the reason you're a good fit for this project; almost nobody building an airfoil surrogate can run it.

- [ ] **J4.** Cross-check three airfoils against NeuralFoil at α=5°, Re=1e6 → **EXPECT** CL agreement within a few percent
  > Not a pass/fail gate — NeuralFoil is itself a fit to XFOIL, with its own Ncrit assumptions. A 20% disagreement on CL means something's wrong with your pipeline. A 3% disagreement is two tools being two tools.

- [ ] **J5.** Commit, tag, push:
  ```bash
  git add -A && git commit -m "M1: XFOIL driver, 20 airfoils x 1 Re -> CSV"
  git tag m1 && git push --tags
  ```

---

## Session K — Slack
**Sun 23 Aug · 0–2 h · pick one, or none**

M1 is done at J5. This session exists so that a slipped weekday doesn't cost you the milestone. If nothing slipped, choose:

- **A — De-risk M2 (highest value).** 100 airfoils × 1 Re across 20 workers with `ProcessPoolExecutor`. Measure wall time, extrapolate to 1,600 × 5 Re, watch for a worker that hangs. This is the only genuinely unknown thing left in Phase 0.
- **B — Geometry canonicalization.** Cosine-resample every airfoil to a fixed point count for use as ML input. Needed at M3, not now, and the format is fresh in your head after Session F.
- **C — Nothing.** Legitimate, and the correct answer if the week was hard. The failure mode for this project is not a missed Sunday; it's an intense August followed by a silent October. You're a week ahead of a plan that runs to December.

**Do not** start the full M2 generation run this week, even though the machine could do it in an hour. M2's deliverable is a documented dataset with a data card, and it wants its own session.

---

## M1 COMPLETION GATE

Sign off only when all of these are true:

- [ ] `which xfoil` returns nothing; the binary path lives in `configs/paths.toml`
- [ ] The UIUC archive is in `data/raw/`, and `uiuc_audit.csv` describes it
- [ ] `run_polar` reproduces CL = 0.5580 for NACA 0012 at α=5°, Re=1e6
- [ ] Garbage input, post-stall alphas, and an induced hang are all handled without intervention
- [ ] `pgrep xfoil` is empty after a timeout; no temp directories leak
- [ ] `m1_polars.csv` has 820 rows, with a `converged` flag rather than dropped cases
- [ ] The lift-curve slope, CL(0), CD floor, and stall angle all match your own expectations
- [ ] Tagged `m1` and pushed

**Due Sun 30 Aug. This plan lands it Sat 22.** If any weekday session slips, drop Session K and use next weekend — you still have seven days of margin. If you're genuinely behind by Saturday, cut to 10 airfoils rather than skipping Session I; the hardening is the milestone, the airfoil count isn't.

---

## What to bring me

Same deal as last week — errors and concepts, not tasks:

- The `TimeoutExpired` / process-group code, if H2 fights you. Ten minutes of my time, forty of yours.
- Any audit finding you can't explain, especially a file whose coordinates look valid but produce a nonsense polar.
- Anything where your aerodynamic intuition and the CSV disagree. That's the interesting kind of bug and it's worth interrupting the checklist for.
