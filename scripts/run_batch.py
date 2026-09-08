"""Parallel batch driver for XFOIL sweeps.

Coming from OpenMP/MPI, the mapping is:

    ThreadPoolExecutor    ~ OpenMP threads   (shared address space)
    ProcessPoolExecutor   ~ MPI ranks        (separate; args/results pickled)
    executor.map(...)     ~ schedule(static)
    submit + as_completed ~ schedule(dynamic), which is what we want here:
                            runtimes span 0.6s to 120s, so static chunking
                            would leave workers idle behind one hang.

THREADS, NOT PROCESSES, and this is the non-obvious bit. The GIL does not
matter here because no XFOIL arithmetic happens in Python. Each task spends
essentially all its wall time blocked in `proc.communicate()`, which releases
the GIL; the real work is in a separate OS process either way. Threads then
avoid pickling, avoid fork-safety questions, share the result list directly,
and handle Ctrl-C better. `--executor process` is there if you want to prove
it to yourself -- the Executor API is identical, so it is a one-word change.

Usage:
    # de-risk run: 100 airfoils, one Re
    uv run scripts/run_batch.py --re 1e6 --limit 100 --workers 20 \
        --out data/processed/batch_derisk.csv

    # same thing serially, for the equivalence check
    uv run scripts/run_batch.py --re 1e6 --limit 100 --workers 1 \
        --out data/processed/batch_serial.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from airfoil_surrogate.xfoil import run_polar_from_dat, preflight, resolve_xfoil_bin, N_PANELS_DEFAULT  # noqa: E402

CASE_TIMEOUT_S  = 10.0   # Session L: a hang holds a worker for the full
                         # timeout at the tail of a batch, so this is a
                         # scheduling parameter. Median sweep 0.84s at N=160.
RETRY_TIMEOUT_S = 3.0    # was 15.0. A two-alpha sweep incl. process startup
                         # measured 25-35 ms on 2026-09-08, so a single-alpha
                         # cold start is ~100x inside this. The old value was
                         # longer than the whole-sweep timeout, backwards.
N_PANELS = N_PANELS_DEFAULT  # fixed for the entire M2 dataset, see xfoil.py


def one_case(job: dict) -> dict:
    """One (airfoil, Re) sweep. Runs in a worker. MUST NOT RAISE.

    An exception here would be invisible until someone calls .result(), and
    the natural way to write the loop swallows it entirely. Catching at the
    boundary and returning it as data means a crashed case looks like every
    other failed case: present in the output, flagged, counted.
    """
    try:
        rows, meta = run_polar_from_dat(
            job["dat"], job["re"], job["alphas"],
            xfoil_bin=job["xfoil_bin"],
            n_panels=N_PANELS,
            timeout_s=CASE_TIMEOUT_S,
            retry_timeout_s=RETRY_TIMEOUT_S,
        )
        return {"job": job, "rows": rows, "meta": meta, "error": None}
    except Exception:
        return {"job": job, "rows": None, "meta": None,
                "error": traceback.format_exc()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--re", type=float, nargs="+", default=[1e6])
    ap.add_argument("--alpha-min", type=float, default=-5.0)
    ap.add_argument("--alpha-max", type=float, default=15.0)
    ap.add_argument("--alpha-step", type=float, default=0.5)
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw/uiuc"))
    ap.add_argument("--limit", type=int, default=None,
                    help="first N airfoils, sorted by name (deterministic)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--executor", choices=("thread", "process"),
                    default="thread")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--xfoil-bin", type=Path, default=None)
    args = ap.parse_args()

    xfoil_bin = resolve_xfoil_bin(args.xfoil_bin)
    # 0.5 * step, not 1.0 * step: `arange` can otherwise overshoot the end by
    # one point through float accumulation.
    alphas = np.arange(args.alpha_min,
                       args.alpha_max + 0.5 * args.alpha_step,
                       args.alpha_step)

    # sorted() so --limit picks the same airfoils every run (remeber limit in first (limit) number of airfoils get selected)
    dats = sorted(args.raw_dir.glob("*.dat"))
    if args.limit:
        dats = dats[:args.limit]

    jobs = [
        {"dat": d, "re": re, "alphas": alphas, "xfoil_bin": xfoil_bin,
         "key": (d.name, re)}
        for d in dats for re in args.re #loop over airfoils and Reynolds number, creates dictionary of jobs
    ]
    n_expected = len(jobs) * len(alphas)
    print(f"{len(dats)} airfoils x {len(args.re)} Re = {len(jobs)} jobs, "
          f"{len(alphas)} alphas -> {n_expected} rows expected")
    print(f"{args.executor} pool, {args.workers} workers, N_panels={N_PANELS}, "
          f"timeout {CASE_TIMEOUT_S}s")

    print("preflight...", end=" ", flush=True)
    preflight(xfoil_bin=xfoil_bin,n_panels=N_PANELS)
    print("ok")

    Pool = ThreadPoolExecutor if args.executor == "thread" else ProcessPoolExecutor #uses thread or process pool depending on input argument
    results: dict[tuple, dict] = {}
    t0 = time.perf_counter()
    done = 0

    with Pool(max_workers=args.workers) as ex:
        futures = {ex.submit(one_case, j): j["key"] for j in jobs}
        # as_completed yields in FINISH order, not submit order. Results are
        # keyed and re-sorted below so the CSV is byte-identical regardless of
        # worker count -- that is what makes the serial/parallel diff valid.
        for fut in as_completed(futures): #evaluates one any job is done and futures is populated
            key = futures[fut] #obtain the key from the job that finished
            try: # needed to avoid exceptions
                res = fut.result() #opens the result (dict produced by one case)
            except Exception:
                # Only reachable if one_case itself failed to catch, or the
                # worker process died. Never let it kill the batch.
                res = {"job": {"key": key}, "rows": None, "meta": None,
                       "error": traceback.format_exc()}
            results[key] = res #accumulate the result to a dictionary of results, do not append to preserve order
            done += 1
            if done % 25 == 0 or done == len(jobs):
                el = time.perf_counter() - t0
                rate = done / el
                print(f"  {done}/{len(jobs)}  {el:6.1f}s  "
                      f"{rate:5.2f} job/s  eta {(len(jobs)-done)/rate:6.1f}s",
                      flush=True)

    wall = time.perf_counter() - t0

    # ---- assemble in deterministic order ---------------------------------
    row_list = []
    errors, hangs, retry_att, retry_rec = [], [], 0, 0
    for j in jobs: #note it iterates on jobs (deterministic) instead of on results (depends on completion order)
        res = results.get(j["key"]) #get returns none instead of raising if that particular job failed
        if res is None or res["error"]:
            errors.append((j["key"], res["error"] if res else "missing"))
            continue
        meta = res["meta"]
        if meta["timed_out"]:
            hangs.append(j["key"])
        retry_att += meta["n_retry_attempted"]
        retry_rec += meta["n_retry_recovered"]
        for r in res["rows"]: #create row list for csv export
            row_list.append({
                "airfoil": j["dat"].name, "re": j["re"], "mach": meta["mach"],
                **r,
                "timed_out": meta["timed_out"], "exit_code": meta["exit_code"],
                "runtime_s": meta["runtime_s"],
                "name_sanitized": meta["name_sanitized"],
            })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if row_list:
        with args.out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row_list[0].keys()))
            w.writeheader()
            w.writerows(row_list)

    # ---- the gates -------------------------------------------------------
    n_conv = sum(r["converged"] for r in row_list)
    print(f"\nwall {wall:.1f}s  |  {len(row_list)}/{n_expected} rows  |  "
          f"{n_conv} converged ({100*n_conv/max(len(row_list),1):.1f}%)")
    print(f"retry {retry_rec}/{retry_att} recovered")
    print(f"hangs {len(hangs)}/{len(jobs)}"
          + (f"  {hangs[:8]}" if hangs else ""))
    print(f"exceptions {len(errors)}")
    for key, tb in errors[:3]:
        print(f"  !! {key}\n{tb}")

    if len(row_list) != n_expected:
        print(f"\n*** ROW COUNT MISMATCH: {len(row_list)} != {n_expected} ***")
        return 1

    # Extrapolation to the full M2 run
        per_job = wall / len(jobs)
    n_full = 1650 * 5          # airfoils x Re = jobs, not airfoils
    print(f"\nper job {per_job:.2f}s wall  ->  {n_full} jobs "
          f"({n_full//5} airfoils x 5 Re) in {per_job*n_full/60:.1f} min "
          f"at this worker count")
    return 0


if __name__ == "__main__":
    # Required for ProcessPoolExecutor on spawn platforms, and harmless
    # otherwise. Without it a process pool re-imports this module in each
    # worker and forks recursively.
    raise SystemExit(main())