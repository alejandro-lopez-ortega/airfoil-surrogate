# Airfoil Surrogate Project — Execution Plan
**Planning horizon:** 11 Aug 2026 → 20 Dec 2026
**Owner's budget:** 6–10 h/week (plan assumes 8 h/week average)
**Status at plan date:** DL specialization complete; MLOps not started; no code written

---

## 1. Objectives

**Primary objective (career pivot).** Produce one publicly visible, end-to-end ML system — data generation through deployed inference — in the scientific-ML domain where your aerospace/CFD background is a genuine differentiator. The artifact is a public GitHub repo plus a written technical post, not a notebook.

**Secondary objective (skills).** Convert the DeepLearning.AI MLOps specialization from abstract coursework into applied practice by treating this repo as the substrate for every concept in the course.

**Explicitly NOT an objective.** Direct revenue in 2026. NeuralFoil already occupies the "fast airfoil polars" space with a published paper and a mature open-source implementation. Do not build this expecting to sell it. Income follows the pivot, on a 12–24 month horizon, via role change or consulting.

### Success criteria (measured 20 Dec 2026)

| # | Criterion | Target |
|---|---|---|
| S1 | Surrogate accuracy vs. XFOIL on held-out airfoils | Median Cd error < 5%, Cl error < 0.02 |
| S2 | Benchmarked head-to-head against NeuralFoil | Comparison table published, whatever the result |
| S3 | Reproducibility | `git clone` → one command → reproduces reported metrics |
| S4 | Deployment | Public inference endpoint + UI, p95 latency < 100 ms |
| S5 | Communication | Technical writeup published, honest about limitations |

S5 is the one that actually does the career work. If you can only finish one thing, finish that.

---

## 2. Time budget and calendar

### Weekly rhythm

| Slot | Hours | Use for |
|---|---|---|
| Mon–Thu evenings | 1 h × 4 | **Low-context work**: course videos, reading, small edits, writing tests, documentation |
| Alternate Friday off | ~3 h net | **High-context work**: new code, debugging |
| Sat + Sun | ~3 h combined (wildcard) | **High-context work**, training runs |
| **Total** | **~8 h/week** | |

**Rule:** never start a new subsystem in a 1-hour weeknight block. Context reload eats the whole hour and you end the week with nothing. Weeknights are for work that survives being interrupted.

### Calendar (week beginning Monday)

| Wk | Week of | Status | Phase |
|---|---|---|---|
| 1 | Aug 10 | Partial (starts Tue) | 0 |
| 2 | Aug 17 | Full | 0 |
| 3 | Aug 24 | Full | 0 |
| 4 | Aug 31 | Full | 0 |
| 5 | Sep 7 | Full (Labor Day Mon) | 1 |
| 6 | Sep 14 | **VACATION — 0 h** | — |
| 7 | Sep 21 | Full | 1 |
| 8 | Sep 28 | Full | 1 |
| 9 | Oct 5 | Full | 2 |
| 10 | Oct 12 | Full | 2 |
| 11 | Oct 19 | Full | 2 |
| 12 | Oct 26 | Full | 2 |
| 13 | Nov 2 | Full | 2 |
| 14 | Nov 9 | Full | 2 |
| 15 | Nov 16 | Full | 2 |
| 16 | Nov 23 | **Thanksgiving — ~3 h** | 3 |
| 17 | Nov 30 | Full | 3 |
| 18 | Dec 7 | Full | 3 |
| 19 | Dec 14 | Full | 3 |
| 20 | Dec 21 | **HOLIDAY — 0 h** | — |
| 21 | Dec 28 | **HOLIDAY — 0 h** | — |

**Effective budget: ~17.5 working weeks ≈ 140 hours.**

> Adjust the September vacation week if it isn't Sep 14. Everything downstream shifts by the same amount — do not compress Phase 0 to absorb it.

---

## 3. Phases and milestones

### Phase 0 — Foundation & data generation
**Weeks 1–4 (Aug 11 → Sep 6) · ~32 h**

| ID     | Milestone        | Due            | Definition of done                                                                                                                                                                                                               |
| ------ | ---------------- | -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **M0** | Environment live | **Fri Aug 21** | WSL2 + Python env; XFOIL builds and runs from shell; `torch.cuda.is_available()` is True *and* a benchmark matmul confirms the 5090 is actually being used; NeuralFoil installed and reproduces a sample polar; repo initialized |
| **M1** | XFOIL driver     | **Sun Aug 30** | Python driver runs 20 airfoils × 1 Re × alpha sweep → CSV. Handles convergence failure and process hangs without human intervention                                                                                              |
| **M2** | Dataset v1       | **Sun Sep 6**  | Full UIUC database (~1,600 airfoils) × 5 Re × alpha sweep, parallelized, saved as Parquet with convergence flags. Data card written (schema, provenance, known gaps)                                                             |

M1 is the highest-risk milestone in the whole plan and it is nothing to do with ML. See §5.

### Phase 1 — Baseline model
**Weeks 5, 7–8 (Sep 7 → Oct 4, minus vacation) · ~24 h**

| ID | Milestone | Due | Definition of done |
|---|---|---|---|
| **M3** | Working surrogate | **Sun Oct 4** | LightGBM baseline **and** MLP, both trained; held-out error on Cl/Cd/Cm reported with a group-wise split; benchmarked against NeuralFoil and XFOIL truth; results written up in the repo |

**M3 is the project's load-bearing checkpoint.** At this point you have something real and defensible even if everything after it collapses. Treat the date as hard.

> **Decision gate — Oct 4.** If M3 has slipped more than two weeks, do not slide the schedule. Cut scope permanently: drop to 3 Reynolds numbers, drop the MLP, ship the GBM. A finished small thing beats an unfinished large one.

### Phase 2 — MLOps, applied
**Weeks 9–15 (Oct 5 → Nov 22) · ~56 h**

Start the MLOps specialization here, not earlier — you now have your own system to apply it to instead of the course's toy dataset. Split roughly 4 h/week course, 4 h/week repo.

| ID | Milestone | Due | Definition of done |
|---|---|---|---|
| **M4** | Reproducibility | **Sun Oct 25** | Dataset under DVC; experiments tracked (MLflow local or W&B free tier); config-driven training; clean clone reproduces M3 metrics; pytest + ruff in GitHub Actions |
| **M5** | Serving | **Sun Nov 22** | FastAPI endpoint, Dockerized; Gradio UI (coordinates in → polars out); latency benchmark vs. XFOIL; deployed to a free or ~$5/mo host |

> **Course caveat.** The DeepLearning.AI MLOps specialization leans heavily on TFX/TensorFlow Extended, which is not the stack you'd actually use here or the one most employers ask about. If it starts feeling like tooling archaeology, take Course 1 (lifecycle framing, genuinely good) and Course 4 (deployment), and spend the reclaimed hours on Docker/FastAPI/MLflow directly in your own repo. Decide by end of Week 11.

### Phase 3 — Ship & communicate
**Weeks 16–19 (Nov 23 → Dec 20) · ~27 h**

| ID | Milestone | Due | Definition of done |
|---|---|---|---|
| **M6** | Public release | **Sun Dec 20** | Repo public with a real README (problem, method, results, limitations); technical writeup published with plots and honest error analysis vs. NeuralFoil; LinkedIn post linking both |

### Phase 4 — 2027 (plan in January, do not scope now)
Where the actual novelty lives, once Phase 1–3 exists:
- **Inverse design** — conditional generative model over airfoil shapes given a target polar. Different and more impressive ML skillset (generative modeling), and NeuralFoil itself becomes your fast evaluator, so there's no data-generation cost at all.
- **3D / propeller sections** — less well covered than 2D, more commercially relevant to UAV/eVTOL.
- **Aviation weather ML** — the income-oriented idea, still viable, now with an MLOps pipeline you can reuse wholesale.

---

## 4. Computational resources

### Hardware — you are massively over-provisioned, and that's useful to know

| Resource | Spec | Role in this project |
|---|---|---|
| CPU | Ryzen 9950X3D, 16C/32T | **The workhorse.** XFOIL is single-threaded, so dataset generation is an embarrassingly parallel map. Use ~24 worker processes (leave headroom for the desktop) |
| RAM | 64 GB | Entire dataset fits in memory many times over. Skip streaming dataloaders and all associated complexity |
| GPU | RTX 5090, 32 GB | Overkill for Phase 1 — a few-hundred-thousand-row tabular regression trains in seconds. Earns its keep in Phase 4 (Cp-distribution models, generative work, large HPO sweeps) |
| Storage | NVMe | Coefficients-only dataset ≈ tens of MB. With Cp distributions, a few GB. Non-issue |

**Estimated dataset generation wall time:** ~1,600 airfoils × 5 Re × alpha sweep, at a few seconds per polar single-threaded, across 24 workers → **well under an hour**. Data generation is not your bottleneck. Your bottleneck is calendar time and context-switching, which is why the schedule above is built around block sizes rather than compute.

**5090-specific gotcha:** Blackwell (sm_120) needs CUDA 12.8+ and a PyTorch build with matching kernels. Verify at M0 with an actual timed benchmark — a mismatched build can silently fall back to CPU or run through slow PTX JIT and you'll waste a session wondering why training is slow.

### Cloud

**Budget: $0 through December.** You do not need cloud compute for any of Phases 0–3; your desktop is faster than anything you'd rent affordably. The only spend is demo hosting at M5 — Hugging Face Spaces free tier, or Fly.io / Render at roughly $5–7/month. Revisit only if Phase 4 goes to 3D CFD or large generative sweeps, and then use spot instances.

### Software stack

| Layer | Choice | Note |
|---|---|---|
| OS / env | WSL2 Ubuntu 24.04 | XFOIL builds and subprocess handling are far saner on Linux. Keep Windows for flight sim |
| Python | 3.12 + `uv` | `uv` for env and dependency management — fast, reproducible |
| Solver | XFOIL 6.99, built from source | Drive via `subprocess`, not a wrapper library — you need timeout control |
| Geometry | UIUC airfoil database | Cosine-resample to fixed N points. Consider CST parameterization as an alternative input representation later |
| Data | numpy, polars, pyarrow (Parquet) | |
| Baseline | scikit-learn, LightGBM | **A GBM must be beaten before an NN is justified.** On tabular data it often isn't — report both honestly |
| DL | PyTorch 2.x (cu128) | |
| Benchmark | NeuralFoil, AeroSandbox | Your reference standard |
| Tracking | MLflow (local) or W&B free tier | |
| Data versioning | DVC | Local or Drive remote |
| Config | Hydra, or YAML + pydantic-settings | |
| Serving | FastAPI + uvicorn + Docker | |
| UI | Gradio | Do **not** build a React frontend. It will eat 20 hours and impress no one who matters |
| CI | GitHub Actions, pytest, ruff | |

---

## 5. Known risks and gotchas

**Ranked by how much time they'll cost you if unhandled.**

1. **XFOIL hangs waiting on stdin.** It will block forever on malformed input rather than erroring. Every case gets a per-case timeout, an isolated temp working directory, and a fresh process. Never reuse a process across cases. *This is the #1 reason this project stalls in week 3.*

2. **Train/test leakage via random row splits.** NACA 2412 at twelve angles of attack is not twelve independent samples. Split by **airfoil**, not by row. A random split will make your test error look roughly an order of magnitude better than reality — and it's the mistake a reviewer will spot in ten seconds.

3. **Non-convergence is signal, not noise.** Record the convergence flag as a label rather than silently dropping failed cases. NeuralFoil trains a confidence output on exactly this; the idea is worth borrowing.

4. **UIUC file format inconsistency.** Selig vs. Lednicer ordering, stray headers, reversed point order, duplicate leading-edge points. Write a defensive parser in M1 or lose a full session to it in M2.

5. **Cd spans orders of magnitude.** Predict `log(Cd)`, not `Cd`. Report errors in percent, not absolute.

6. **Scope creep toward "product."** Every hour spent on auth, billing, or landing pages is an hour not spent on S5. There is no product here. Build the portfolio piece.

---

## 6. Fallback / cut list

If you fall behind, cut in this order — do not extend the schedule:

1. Drop deployment hosting (M5); a local Docker container plus a recorded demo is 90% of the credit
2. Drop the MLP; ship the GBM with honest framing
3. Drop from 5 Reynolds numbers to 3
4. Drop DVC; document the data generation command instead

**Never cut:** M3 (a working, honestly evaluated model) or M6 (the writeup). Those two are the entire career argument.

---

## 7. Next action

**This week (by Fri Aug 21):** M0 only. WSL2, Python env, XFOIL compiled and running, PyTorch confirmed on the 5090, repo skeleton, NeuralFoil installed and reproducing one sample polar.

Nothing else. Do not start the driver until XFOIL runs from a shell.
