# v2 runbook — the sparse-coverage screen, dataset v2, both models rerun

**Why:** `b707b` and `b707c` have no points aft of 60% / 70% chord. The CST fit and XFOIL's spline both invented the missing shape, `fit_max_dy` could not see it, and the MLP returned cd ≈ 5.5 × 10¹¹. The fix goes at the source: a geometric, a-priori screen in `build_manifest.py`, alongside `THICKNESS_MAX`.

**What reruns:** audit → manifest v2 → dataset v2 → GBM, MLP, analysis.
**What does not:** XFOIL, `fit_cst.py`, `make_folds.py`, `eval_neuralfoil.py`, `qc_polars.py`. v2 only drops airfoils, so every input is reused.

**Files (11):** `versions.py` is new. Modified: `train_gbm`, `run_cv`, `analyze_cv`, `train_mlp`, `tail_diagnostics`, `compare_neuralfoil`, `paired_check` (paths only), `build_dataset` (manifest-driven, two named-set checks), `audit_uiuc` (one new measurement), `build_manifest` (the screen, versioned outputs, subset check). They ship with `DATA_VERSION = "v1"` and `GAP_MAX = None`.

Each step ends with a gate. **Do not proceed past a failed one.**

---

## 0 · Copy in, prove it inert on v1  (~5 min)

- [ ] `git status` clean. Copy the 11 files into `scripts/`. Read `git diff` for `build_dataset.py` and `build_manifest.py` — the only two with new logic.
- [ ] **Gate A — the dataset checks, on the existing v1 parquet:**
  ```bash
  uv run scripts/build_dataset.py --check
  ```
  → `data v1: 295,653 rows  1612 airfoils (1628 manifest - 16 dead)`. It now also reads the manifest rather than the fold file, and checks that the non-airfoil set is exactly `{b707b, b707c}`. Needs `data/processed/cst_shape_check_v1.csv` from Wednesday's census.
- [ ] **Gate B — the MLP, bit-exact, through every changed import:**
  ```bash
  uv run scripts/run_cv.py --model mlp --folds 0 --out /tmp/m0.parquet
  uv run python - <<'EOF'
  import numpy as np, pandas as pd
  a = pd.read_parquet("/tmp/m0.parquet")
  b = pd.read_parquet("results/m3_oof_mlp_v1.parquet"); b = b[b.fold == 0]
  m = a.merge(b, on=["airfoil", "re", "alpha"], suffixes=("_new", "_old"), validate="one_to_one")
  for t in ("cl", "log10_cd", "cm"):
      print(t, np.abs(m[f"{t}_pred_new"] - m[f"{t}_pred_old"]).max())
  EOF
  ```
  → zeros.
- [ ] **Gate C — nothing lands in a new place:**
  ```bash
  uv run scripts/analyze_cv.py && git status --short results/
  ```
  → only `results/m3_gbm_v1.md` modified, and `git diff` shows only the commit line. Then `git checkout results/`.
- [ ] Commit: `m3w2: versions.py -- dataset version in one place (inert for v1)`

## 1 · Audit  (~1 min)

- [ ] ```bash
  cp data/processed/uiuc_audit.csv /tmp/audit_before.csv
  uv run scripts/audit_uiuc.py
  ```
- [ ] **Gate — every old column unchanged, five new ones added:**
  ```bash
  uv run python - <<'EOF'
  import pandas as pd
  a, b = pd.read_csv("/tmp/audit_before.csv"), pd.read_csv("data/processed/uiuc_audit.csv")
  pd.testing.assert_frame_equal(a, b[a.columns]); print("old columns identical; new:", sorted(set(b.columns) - set(a.columns)))
  EOF
  ```

## 2 · Look, then choose `GAP_MAX`

- [ ] The distribution over the 1,628 v1 airfoils:
  ```bash
  uv run python - <<'EOF'
  import sys; sys.path.insert(0, "scripts")
  import pandas as pd
  from pathlib import Path
  from make_folds import read_manifest
  d = pd.read_csv("data/processed/uiuc_audit.csv")
  acc = d[d.filename.isin(read_manifest(Path("configs/airfoils_m2.txt")))]
  print(len(acc), "v1 airfoils\n", acc.max_gap.describe(percentiles=[.5, .9, .95, .99]).round(4).to_string())
  print(pd.cut(acc.max_gap, [0, .05, .10, .15, .20, .25, .30, .40, 1.01]).value_counts().sort_index().to_string())
  print(acc.nlargest(15, "max_gap")[["filename", "point_count", "max_gap", "x_gap_upper",
        "x_gap_lower", "max_thickness"]].to_string(index=False))
  EOF
  ```
- [ ] **What to expect**, from AeroSandbox's copy of UIUC (2,112 accepted): median 0.05, 99th percentile 0.10, max 0.16, nothing between 0.16 and 0.30. Yours should add `b707b` (0.40) and `b707c` (0.30), alone. **If anything else lands between 0.20 and 0.30**, overlay it before deciding: `uv run scripts/cst_shape_check.py <name>`.
- [ ] Set `GAP_MAX` in `build_manifest.py`. The dose-response in the comment beside it supports 0.20: fit invention stays at noise up to 0.20 and departs between 0.20 and 0.25. Add one line with your own distribution's numbers, and fill the EXPECT list in `c_sparse_coverage`'s docstring.

## 3 · The v2 manifest

- [ ] ```bash
  uv run scripts/build_manifest.py --manifest configs/airfoils_m2_v2.txt \
      --parent configs/airfoils_m2.txt --tag m2_v2
  ```
  → `subset of configs/airfoils_m2.txt: 1628 -> N, dropped [...]`. The dropped list should match your EXPECT list. **If it stops** with "dropped for a reason other than sparse_coverage", an older screen or the audit changed underneath. Find out why before going further.
- [ ] `git add configs/airfoils_m2_v2.txt` — `configs/` is the tracked anchor, like the fold file.

## 4 · Dataset v2

- [ ] `versions.py`: `DATA_VERSION = "v2"`
- [ ] `build_dataset.py`: `MANIFEST_AIRFOILS["v2"] = N`, from step 3.
- [ ] ```bash
  uv run scripts/build_dataset.py
  ```
  → `data v2: ...`. If the screen caught a dead airfoil, it's listed under "dead airfoils this manifest excludes up front". The non-airfoil check passes with the empty set — that's the check that the screen worked.
- [ ] Commit: `m3w2: v2 manifest + dataset -- sparse_coverage screen, GAP_MAX = ...`

## 5 · Predictions, in `NOTES.md`, before either model sees v2

Some prompts:
- GBM cl MAE, v2 against v1's 0.0615 — does removing two airfoils move a bounded model at all?
- MLP cl MAE against v1's 0.0429, and **cd in original units** against v1's 4.85 × 10⁷.
- Does fold 2 stop being the worst fold?
- On the six census-flagged airfoils that remain (`goe440`, `goe481`, `goe462`, `goe802a/b`, `dbln526`), does the MLP still lose to the GBM?

## 6 · Reruns  (~6 min of compute)

**GBM first.** `train_mlp.py`'s fold-0 comparison and `paired_check.py` read the GBM of the same version.

- [ ] ```bash
  uv run scripts/run_cv.py --model gbm
  uv run scripts/run_cv.py --model mlp
  uv run scripts/analyze_cv.py
  uv run scripts/analyze_cv.py --oof results/m3_oof_mlp_v2.parquet --tag mlp
  uv run scripts/paired_check.py
  uv run scripts/compare_neuralfoil.py
  ```
- [ ] Seed study on v2 — the bar should be measured on the data it will be used on:
  ```bash
  for s in 42 0 1 2 3; do uv run scripts/train_mlp.py --seed $s; done
  uv run python - <<'EOF'
  import sys; sys.path.insert(0, "scripts")
  import pandas as pd
  from versions import versioned
  rows = []
  for s in (42, 0, 1, 2, 3):
      p = pd.read_parquet(versioned(f"m3_mlp_preds_fold0_s{s}_mae", "parquet"))
      h = pd.read_csv(versioned(f"m3_mlp_curves_fold0_s{s}_mae", "csv")).set_index("epoch")
      rows.append({"seed": s, "cl": (p.cl_mlp - p.cl).abs().mean(),
                   "cd": (10 ** p.log10_cd_mlp - 10 ** p.log10_cd).abs().mean(),
                   "cm": (p.cm_mlp - p.cm).abs().mean(), "stop": int(h.val_mae.idxmin())})
  d = pd.DataFrame(rows).set_index("seed"); gbm = (p.cl_gbm - p.cl).abs().mean()
  print(d.round(5).to_string()); print(d[["cl", "cd", "cm"]].agg(["mean", "std"]).round(5).to_string())
  sd = d.cl.std(); bar = max(0.003, 2 * sd)
  print(f"\nseed SD {sd:.5f} -> BAR {bar:.4f}   MLP {d.cl.mean():.4f} vs GBM {gbm:.4f}: "
        f"{(gbm - d.cl.mean()) / bar:.1f} bars")
  EOF
  ```
- [ ] Commit the v2 results — one parquet per model per version (Wednesday's tracking rule).

---

**Afterwards:** v1 stays exactly as committed. It's the record of what happened, and the write-up needs both. The Friday sweep runs on v2.
