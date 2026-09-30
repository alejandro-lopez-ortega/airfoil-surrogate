# M3 week 3: actions in priority order

**Deadline:** tag `m3` by **Sun 4 Oct**. This list replaces Monday's day-by-day checklist.
**How to use it:** start at the top and stop whenever time runs out. Items 1–7 get M3 tagged; everything after them can wait.
**If you only get one sitting this week:** do 1–4, about 30 minutes. I draft the write-up from what you send.

| | action | your time |
|---|---|---|
| [ ] 1 | Save everything to GitHub | 5 min |
| [ ] 2 | Measure the near-duplicate leak | 15 min |
| [ ] 3 | Run the analysis report for the shipped model | 5 min |
| [ ] 4 | Send me the files for the write-up | 5 min |
| [ ] 5 | Read the write-up draft once and fix what's wrong | 1–1.5 h |
| [ ] 6 | Tidy the repo: README, NOTES, v1 card | 15 min, any time |
| [ ] 7 | Tag M3 | 15 min, by Sunday |

All commands run from the repo root.

---

## 1. Save everything to GitHub (5 min)

**Why first:** if last week's work exists only on this machine, one bad day loses it.

Save this file as `notebooks/M3_week3_checklist.md`, replacing Monday's if you saved it. Then:

```bash
git status
```

- If it says `ahead of 'origin/main'` and lists nothing else: run `git push`. Done.
- Otherwise:

```bash
git add -A
git status          # everything under "Changes to be committed" should be yours
git commit -m "m3w2: close week 2 -- shipped mlp_tuned, linear baseline, notes"
git push
```

**Done when** `git status` shows `nothing to commit, working tree clean` and `up to date with 'origin/main'`.

---

## 2. Measure the near-duplicate leak (15 min)

**What it is.** A few sections are in the UIUC database twice, under two names: `s9104` and `s9104BTE` differ only at the trailing edge. If one copy sat in a training fold and the other in a test fold, the model was tested on a shape it had effectively already seen, so its score is slightly flattering. Week 1 promised to measure this (decision 2, 14 Sep). It is the only leak still open:

| possible leak | status |
|---|---|
| One airfoil's rows split between training and test | closed in week 1: folds are split by airfoil |
| Early stopping judged on airfoils the model trains on | closed: validation airfoils are held apart |
| Scaling or the floor computed with test data | closed: training airfoils only, fold by fold |
| Hyperparameters chosen on fold 0, whose training airfoils are other folds' test airfoils | stated in the README; far below the noise |
| **The same section twice, one copy on each side** | **this step** |
| NeuralFoil trained on XFOIL runs of probably the same sections | not a leak in your models: it's why NeuralFoil is a reference, not a competitor |

**Steps**

1. Save `leak_check.py` into `scripts/`.
2. Run it and keep what it prints. It takes a few seconds; the script writes nothing, and `tee` saves the output:
   ```bash
   uv run scripts/leak_check.py | tee results/m3_leak_v2.txt
   ```
3. Copy the last line, the one starting `For the write-up:`, into `NOTES.md` under a dated heading, e.g. `## 2026-09-30 — near-duplicate leak measured`.
4. Commit:
   ```bash
   git add scripts/leak_check.py results/m3_leak_v2.txt NOTES.md
   git commit -m "m3w3: near-duplicate leak measured"
   git push
   ```

**What to expect**

- First line: `1609 airfoils with rows in data v2`.
- The two known pairs from the notes, `s9104`/`s9104BTE` and `goe802a`/`goe802b`: how close their shapes are, and whether they sit in different folds (a possible leak) or the same fold (no leak).
- The 20 closest pairs in different folds, then each model's cl MAE with and without the airfoils that have a twin.
- Last, the `For the write-up:` line. If the MAE moves by less than 0.003 (the noise bar), the leak is negligible, and that line is the whole result.
- If it prints `STOP`, send me the message. Nothing is broken; a file or column name differs from what I assumed.

---

## 3. Run the analysis report for the shipped model (5 min)

**Why:** the write-up describes where the shipped model is weak: by Re, post-stall, on oscillating polars, and its worst airfoils. Those tables and plots exist for the GBM but not yet for `mlp_tuned`.

```bash
ls results/m3_oof*_v2.parquet
uv run scripts/analyze_cv.py --oof results/m3_oof_mlp_tuned_v2.parquet --tag mlp_tuned
git add results/
git commit -m "m3w3: analyze_cv report for the shipped model"
git push
```

- `ls` shows the tuned model's file. If it isn't called `m3_oof_mlp_tuned_v2.parquet`, use the name it shows.
- **Done when** a report named after the tag is in `results/` (e.g. `m3_mlp_tuned_v2.md`), with its figures under `results/figs/`.
- If it errors, send me the last 20 lines.
- **Ignore the report's worst-Re column.** It uses each airfoil's single worst row, so one post-stall point can decide it. The write-up won't use it (see 4).

---

## 4. Send me the files for the write-up (5 min)

Upload these and write "write-up draft":

1. `results/m3_week1_summary.md`
2. `results/m3_models_v2.md`
3. the report from item 3
4. `results/m3_leak_v2.txt` from item 2
5. if it's a new conversation, also `NOTES.md` and `docs/DATA_CARD_v2.md`

I send back two files:

- **`results/m3_summary.md`:** the M3 write-up, organised by finding, every number taken from a results file, gaps marked ⟨…⟩.
- **`results/m3_week1_summary.md`** with a dated corrections block under its title. The original text stays as written. The block corrects the determinism claim, the §4.2 claim and any figures quoted from data card v1 §7.3–7.4, and withdraws the "11 of 20 worst at Re = 1e5" count: the per-Re error table makes the same point without its weakness.

If item 2 or 3 isn't done yet, send what you have; I'll leave the gaps marked.

---

## 5. Read the draft once and fix what's wrong (1–1.5 h)

- Read it start to finish. Fix what's **wrong** first, then what's **unclear**. Leave the wording alone otherwise.
- Every number should come from a results file. If one doesn't, delete the sentence or ask me.
- Fill in or delete every ⟨…⟩, until `grep -c '⟨' results/m3_summary.md` prints `0`.
- Then:
  ```bash
  git add results/m3_summary.md results/m3_week1_summary.md
  git commit -m "m3w3: M3 write-up; week-1 summary corrections"
  git push
  ```

---

## 6. Tidy the repo (15 min, any time, e.g. while waiting for the draft)

**README.md**

a. Milestone table. Replace the M0 and M1 rows with:

```
| M0 | environment: WSL2, GPU, XFOIL built from source, NeuralFoil | done |
| M1 | XFOIL driver: 20 airfoils → CSV, survives non-convergence and hangs; UIUC geometry audit | done — tag `m1` |
```

b. Under **M2 — the polar dataset**, replace the line

```
uv run scripts/run_batch.py ...                 # XFOIL sweeps -- exact invocation: ⟨see NOTES.md, M2⟩
```

with the command from data card §4:

```
uv run scripts/run_batch.py --airfoils configs/airfoils_m2.txt \
    --re 1e5 3e5 1e6 3e6 1e7 --workers 20 \
    --out data/processed/m2_polars_v1.csv      # XFOIL sweeps, ~15 min on 20 threads
```

c. Under **Layout**, add these two lines inside the block:

```
notebooks/   weekly checklists; the manual XFOIL keystroke record
src/         airfoil_surrogate: the UIUC file reader and the XFOIL driver
```

and in the sentence just below the block, replace `⟨package location⟩` with `` `src/airfoil_surrogate/` ``.

d. License: leave `Code: ⟨choose⟩` while the repo is private. Decide before you make it public.

**NOTES.md**

e. In the 2026-09-24 entry, replace

```
v1 card erratum under the title: [ ] added [ ] decided against.
```

with

```
v1 card erratum: [x] added (moved under the title in week 3).
```

f. In the 2026-09-25 entry, replace

```
**Shipped model:** [ ] mlp_tuned_clamp [ ] mlp_tuned
```

with

```
**Shipped model:** [x] mlp_tuned (raw, no clamp; decision at the end of this entry)
```

**docs/DATA_CARD.md** (v1)

g. Cut the erratum at the very end, the 5-line block starting `> **Erratum, 2026-09-24**`, and paste it directly under the title line, so a reader meets it before §7's numbers.

Then:

```bash
git add README.md NOTES.md docs/DATA_CARD.md
git commit -m "m3w3: README gaps filled; notes checkboxes ticked; v1 erratum under the title"
git push
```

**Done when** `grep -c '⟨' README.md` prints `1`: only the license is left.

---

## 7. Tag M3 (15 min, by Sun 4 Oct)

a. **README.md.** Replace the three-line **Status** paragraph at the top with:

```
**Status:** M3 complete, tag `m3` (2026-10-04). Every decision and finding is recorded, dated, in [`NOTES.md`](NOTES.md).
```

Replace the M3 row of the milestone table with:

```
| M3 | surrogate models, benchmarked | done — tag `m3`: [write-up](results/m3_summary.md), [results](results/m3_models_v2.md), [data card v2](docs/DATA_CARD_v2.md) |
```

And change the heading `## Results so far (M3, data v2)` to `## Results (M3, data v2)`.

b. **NOTES.md.** Append this entry, filling in the leak line from item 2:

```
## 2026-10-04 — M3 signed off, tag m3

- Shipped: mlp_tuned (1024 x 5, raw, no clamp). 5-fold airfoil-grouped OOF on data v2:
  cl 0.034, cd 0.00191, cm 0.0045. NeuralFoil large: 0.033, 0.00190, 0.0049.
- Write-up: results/m3_summary.md. Week-1 summary corrected in place (dated block).
- Near-duplicate leak: <the "For the write-up" line from results/m3_leak_v2.txt>
- Handed on, not started: confidence signal; seed ensemble; residual learning on
  the linear baseline; points-as-features; regularised CST refit; depth > 5;
  joint vs independent heads; data card v2 additions. Full list: the "After M3"
  and "Parked" sections of notebooks/M3_week3_checklist.md.
```

c. Commit, tag, push:

```bash
git status                  # only README.md and NOTES.md should be modified
git add README.md NOTES.md
git commit -m "M3 complete: write-up, near-duplicate leak measured, week-1 corrections"
git tag -a m3 -m "M3: surrogate v1 -- mlp_tuned (raw, no clamp); floor/linear/GBM baselines; NeuralFoil reference; 5-fold airfoil-grouped OOF on data v2"
git push --follow-tags
```

**Done when** GitHub shows the `m3` tag. M3 is complete, and the MLOps course starts Monday.

---

## Optional: only if there's time. None of it blocks the tag.

### O1. Does the α frame matter? `stcyr234` (10 min)

**What it is.** `fit_cst.py` rotated every section to lay its chord line flat before fitting; XFOIL ran each file as drawn. For most files the two frames differ by a fraction of a degree; for `stcyr234`, by 3.67°, the most in the corpus. NeuralFoil was given the rotated shape, so if the difference matters, its polar lines up with XFOIL's only after sliding about 3.7° along α. Open since 14 Sep.

1. Save `frame_check.py` into `scripts/`.
2. Run:
   ```bash
   uv run scripts/frame_check.py | tee results/m3_frame_check_v2.txt
   ```
3. Send me the output, add one dated line to `NOTES.md`, and commit the script, the output and NOTES.

**Expect** a best slide near +3.7 or −3.7 at most Re, meaning the difference shows in the numbers, or near 0, meaning it doesn't. Either answer is one sentence in the write-up's limitations.

---

## After M3 (M4 week, not now)

- **Data card v2, in one edit:** §7.11 on the drag floor at low Re, with its §8 flag; the 16 airfoils that converged nowhere; `conv_frac` and `n_dead_re`; the α-frame note; and the R² ≥ 0.95 slope check rerun on all airfoils (v1's was run on the 20-airfoil Re de-risk of 10 Sep). I write the `card_stats.py` additions when you send me the file.

## Parked: written down so they stop nagging. No action.

- **Confidence signal**, the one open decision: input distance, an out-of-range flag, seed-ensemble spread or a convergence head, judged by whether it ranks errors.
- **Seed ensemble** of `mlp_tuned`, which also produces the spread candidate above.
- **Joint vs independent heads** (E3). Expected to make little difference.
- **Residual learning** on floor + linear, for `fx62k153`-type extrapolation and `goe440`'s instability.
- **Points-as-features; a regularised CST refit.**
- **Depth > 5.** The sweep's winner sits on the edge of its grid; the write-up states it.
- **Predicted-polar smoothness.** Matters at M5.
- **Convergence classifier**, with timed-out rows masked.
- **M4 plumbing:** what makes LightGBM vary run to run (the `force_row_wise` hypothesis); validation membership by a per-airfoil hash, so manifest edits stop redrawing it; `analyze_cv`'s worst-Re column; `compare_neuralfoil`'s agreement rates into its results file; DVC for the parquets.

Anything not on this list is not this week's work.
