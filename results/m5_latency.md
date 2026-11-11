# M5 — latency: the surrogate against XFOIL, one polar

2026-11-10, commit 24d5382. AMD Ryzen 9 9950X3D 16-Core Processor, 32 logical CPUs (torch's default: 16 threads), Linux 6.18.33.2-microsoft-standard-WSL2; torch 2.13.0+cu130.

25 airfoils (as `check_api.py`) × 5 Re (1e5, 3e5, 1e6, 3e6, 1e7) = 125 polars of 41 angles, −5° to 15° by 0.5°. One polar at a time.

| | median per polar | p90 | speed-up vs XFOIL (medians) |
|---|---|---|---|
| XFOIL 6.99, N=160, retries on (the dataset's settings) | 1.202 s | 3.534 s | 1× |
| surrogate, CPU, 16 threads | 10.3 ms | 13.1 ms | 117× |
| surrogate, CPU, 2 threads | 13.9 ms | 15.3 ms | 86× |
| surrogate, CPU, 1 thread | 20.3 ms | 21.2 ms | 59× |

XFOIL returned 85.2 % of the requested angles (the surrogate returns all of them); 4 of 125 sweeps hit the 10 s timeout. XFOIL's time includes starting the process and the cold-start retries, as in the dataset build.

XFOIL by Reynolds number:

| Re | median per polar | angles converged |
|---|---|---|
| 1e5 | 1.590 s | 88 % |
| 3e5 | 1.690 s | 74 % |
| 1e6 | 1.170 s | 84 % |
| 3e6 | 0.750 s | 94 % |
| 1e7 | 1.246 s | 86 % |

Every timing: `results/m5_latency.csv`. Rerun: `uv run scripts/bench_latency.py`.
