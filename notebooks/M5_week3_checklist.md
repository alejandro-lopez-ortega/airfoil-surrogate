# M5 — Week 3 of 4: the page
**Window:** Mon 9 Nov → Sun 15 Nov 2026 · **Milestone due:** Sun 22 Nov, tag `m5`
**Goal:** a user uploads a `.dat` file and gets a polar, drawn, from the same container that serves the API. Plus one small speed table against XFOIL.
**Gate:** the page, served from the image, draws n0012's polar from an uploaded file; `check_api.py` against that image still prints `worst 0.000e+00`; `results/m5_latency.md` exists.
**Time:** ~5–6 h. Weeknights 1 h; Friday is write-up and merge.

*Revised Mon 9 Nov after going through the decisions one by one. The first draft was over-scoped.*

> **Week closed Tue 10 Nov, 19:22** — Mon to Fri in two evenings. Merged `m5-ui` to `main`; CI green. `pytest -m data` on the branch before the merge: 10 passed in 397 s. README: the M5 row, the *Serving* block (screenshot, the page, the API, the image, speed), layout, environment, a limitation on the uncalibrated band and closest-airfoil line.
>
> **Host for week 4 decided Tue 10 Nov, 19:41: Google Cloud Run** (see *Week 4's host* below).
>
> - **Mon:** Gradio 6.31.0 in `[project]`; `DEFAULT_ALPHAS` in `features.py`; 112 passed; `check_api.py` host worst 0, median 13.5 ms.
> - **Tue, the page:** `ui.py`, `corpus.py`, `export_corpus_shapes.py`, `test_ui.py`; matplotlib to `[project]`. Section plot added at the user's request (file points, CST fit, closest training airfoil). Finding: leak_check's distance ignored the leading-edge term (seen on e423); fixed — all 18 parameters stored and drawn, LE term in the distance, TE thickness out. Six same-shape twins under two names. 132 passed. n0012 × 1.3 (15.6 %): closest naca0015 at 0.30 % chord = the half-thickness difference. cm dip moves 7° → 9.5° with thickness (parked: likely XFOIL physics). Screenshot `results/figs/m5/ui_example.png`.
> - **The image:** `CMD` → `ui:app`. Compressed 648 MB (+48), unpacked ~2.02 GB (+~140; gradio 83 MB); guess 1 (+150) a hit. Cold start 4,964 / 3,202 ms (was 4,715 / 2,573). Page works in the container; `check_api.py` worst 0, median 15.4 ms. Test stage 131 passed, 1 skipped.
> - **The speed table** (`results/m5_latency.md`, Ryzen 9 9950X3D, WSL2): XFOIL median 1.20 s/polar (p90 3.53 s; 85.2 % of angles; 4/125 hung). Surrogate 10.3 ms at 16 threads (117×), 13.9 ms at 2 (86×), 20.3 ms at 1 (59×). Guess 2 (1 thread): mine 22 ms, the user's 34 ms → mine closer. XFOIL by Re: 3e5 slowest and least converged (74 %), matching the dataset's convergence minimum at 3e5 (10 Sep).

---

## The six decisions, as agreed

1. **The page calls `predict_polar` directly**, the same function the API calls. No HTTP between the page and the model. The default α list (−5 … 15 by 0.5) lives in `features.py` beside `ALPHA_RANGE`, so the page and the API read the same one.
2. **One program, one address.** Gradio attaches to the existing FastAPI app at `/`; `/polar`, `/health`, `/docs` keep working.
3. **Gradio goes in `[project]`** (so does matplotlib). Page code in `src/airfoil_surrogate/ui.py` (`create_ui_app` builds the API app and mounts the page); closest-airfoil code in `corpus.py`. `api.py` is unchanged. The Dockerfile starts `ui:app`.
4. **What the page shows.** Upload a `.dat`; a Re slider on log₁₀ Re from 5 to 7 (default 6); α fixed to the training grid. A section plot (file points, CST-18 fit, closest training airfoil). Four polar plots: cl, cd (log axis) and cm against α, and cl vs cd. A band of ±1 std across the five networks, labelled as their disagreement; hollow markers where `out_of_range`. A diagnostics table. A CSV download. Three examples: n0012, clarky, e423.
5. **No error claims.** The band is labelled *"disagreement between the five networks"*. The closest training airfoil and its distance (largest gap between CST shapes along the chord, LE term included, TE thickness excluded), e.g. *"naca0015, 0.30 % chord away: a close relative"*. Shapes file: `src/airfoil_surrogate/data/corpus_shapes_v2.csv`, 1,609 × 18.
6. **The benchmark, minimal.** `scripts/bench_latency.py`: XFOIL on the 25 `check_api.py` airfoils × 5 Re, serially, the dataset's settings; the surrogate on the same 125 polars at 16, 2 and 1 threads.

## Guesses, scored

1. **Gradio's cost to the image.** Mine +150 MB unpacked; actual ~+140 MB (+48 MB compressed). Hit.
2. **Surrogate, one polar, 1 thread.** Mine 22 ms; the user's 34 ms; actual 20.3 ms. The user's FLOP estimate (1.7 GFLOP) was right; the single core sustains ~85 GFLOP/s, not ~50.

---

## Mon 9 — Gradio installed, the shared α list ✔
## Tue 10 — the page on your machine ✔
## Wed 11 — the page in the image ✔ (done Tue)
## Thu 12 — the speed table ✔ (done Tue)
## Fri 13 — write it down, merge ✔ (done Tue)

## Week 4's host: Google Cloud Run (decided Tue 10 Nov)

Hugging Face now needs PRO ($9/month) for Docker/Gradio Spaces. Fly.io: pay-as-you-go per running machine, ceiling ≈ the always-on price (~$6–7/month for 1 GB). Cloud Run chosen.

**The cost model, worked out on 10 Nov** (request-based billing, us-central1 / us-west1 prices: CPU $0.000024 / vCPU-s, memory $0.0000025 / GiB-s, $0.40 per million requests; free each month: 180,000 vCPU-s, 360,000 GiB-s, 2 M requests, priced at us-central1 rates):
- Assumed 2 vCPU, 2 GiB (memory to be checked with `docker stats`). Per visit, pessimistic (cold start ~10 s + page ~1 s + three computes ~1.5 s ≈ 15 s): 30 vCPU-s, 30 GiB-s, ~50 requests. CPU is the binding limit: ~6,000 visits/month free (~36,000 if visits find the instance warm). Beyond: ~$1.10 per 1,000 visits.
- No minimum instance: one kept warm would cost ~$36/month.
- **Worst case with `max-instances = 1`**: one instance busy all month ≈ $132 compute + ~$72 requests ≈ $200/month. Bandwidth (Gradio's JavaScript per page load) is a separate meter.
- **Protections for week 4:** `max-instances = 1`; a per-IP rate limit on `/polar` in the app (~10 lines); a budget alert (emails only; it doesn't stop spending). Deploy in us-central1 or us-west1 so the free tier applies at face value.

**Week 4 questions this opens:** the real cold start on Cloud Run (it decides 6,000 vs 36,000 free visits); torch's thread count inside Cloud Run (match `OMP_NUM_THREADS` to the vCPUs); the port (Cloud Run sends `PORT`, default 8080; or deploy with `--port 8000`); Google Cloud account, billing, `gcloud`, Artifact Registry.

---

## If you're ahead

- `docker stats` after a warm polar → the container's memory, which sets Cloud Run's `--memory`.
- A count of close relatives (training airfoils within 0.5 % chord) beside the closest-airfoil line.

## Parked

- **Calibrating the band and the distance against error**: the nested experiment (five networks trained on different subsets of four folds, scored on the fifth), and error binned by closest-airfoil distance from the committed OOF predictions. After `m5`.
- **cm on symmetric sections**: n0012's cm is not antisymmetric in α and has a dip near 7° that moves to ~9.5° at 15.6 % thickness. Overlay the XFOIL labels to tell XFOIL physics from network behaviour.
- **leak_check's September result** used the distance without the LE term; rerun with the corrected measure if the leak claim is ever revisited.
- A convergence classifier, NeuralFoil's other half of confidence (parked since M3).
- Custom α range on the page; the container at limited CPUs; API timing; a CI build step.
- Everything parked in earlier weeks, unchanged.
