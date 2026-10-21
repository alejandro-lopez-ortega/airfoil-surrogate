"""Parallel batch driver for XFOIL sweeps.

Coming from OpenMP/MPI, the mapping is:

    ThreadPoolExecutor    ~ OpenMP threads   (shared address space)
    ProcessPoolExecutor   ~ MPI ranks        (separate; args/results pickled)
    executor.map(...)     ~ schedule(static)
    submit + as_completed ~ schedule(dynamic), which is what we want here:
                            runtimes span 0.6s to 10s, so static chunking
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
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from airfoil_surrogate.xfoil import (  # noqa: E402
    N_PANELS_DEFAULT,
    load_airfoil_profiles,
    preflight,
    resolve_xfoil_bin,
    run_polar_from_dat,
)

CASE_TIMEOUT_S  = 10.0   # Session L: a hang holds a worker for the full
                         # timeout at the tail of a batch, so this is a
                         # scheduling parameter. Median sweep 0.84s at N=160.
RETRY_TIMEOUT_S = 3.0    # was 15.0. A two-alpha sweep incl. process startup
                         # measured 25-35 ms on 2026-09-08, so a single-alpha
                         # cold start is ~100x inside this. The old value was
                         # longer than the whole-sweep timeout, backwards.
N_PANELS = N_PANELS_DEFAULT  # fixed for the entire M2 dataset, see xfoil.py

NAN = float("nan")
ROW_COEFFS = ("cl", "cd", "cdp", "cm", "top_xtr", "bot_xtr",
              "top_trans_idx", "bot_trans_idx")


def one_case(job: dict) -> dict:
    """One (airfoil, Re) sweep. Runs in a worker. MUST NOT RAISE.
    Takes one dictionary job, which contains the airfoil data, Reynolds number, alphas, xfoil binary path, and a key. 
    Returns a dictionary with the job, rows, meta information, and any error that occurred during execution.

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

def _row(job, alpha, *, core=None, meta=None, error=None):
    """One CSV row, identical schema whether the case converged, failed to
    converge, timed out, or raised. That invariance is the point: the row
    count becomes a real check, and every failure mode lands in the data
    rather than only in the console scrollback."""
    m = meta or {}
    r = {
        "airfoil": job["dat"].name,
        "re": job["re"],
        "mach": m.get("mach", 0.0),
        "alpha": float(alpha),
        "sweep": "up" if alpha >= 0 else "down",
        "converged": False,
        "converged_via": None,
        "n_panels": m.get("n_panels", N_PANELS),
    }
    r.update({k: NAN for k in ROW_COEFFS})
    if core is not None:
        r.update(core)          # real results overwrite the placeholders
    r.update({
        "timed_out": m.get("timed_out", False),
        "exit_code": m.get("exit_code"),
        "runtime_s": m.get("runtime_s"),
        "name_sanitized": m.get("name_sanitized"),
        "error": error,
    })
    return r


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
    ap.add_argument("--airfoils", type=Path, default=None,
                    help="file of .dat filenames, one per line, # comments "
                         "ignored; overrides --limit")
    args = ap.parse_args()

    xfoil_bin = resolve_xfoil_bin(args.xfoil_bin)
    # 0.5 * step, not 1.0 * step: `arange` can otherwise overshoot the end by
    # one point through float accumulation.
    alphas = np.arange(args.alpha_min,
                       args.alpha_max + 0.5 * args.alpha_step,
                       args.alpha_step)

    # sorted() so --limit picks the same airfoils every run (remeber limit in first (limit) number of airfoils get selected)
    dats = sorted(args.raw_dir.glob("*.dat"))
    if args.airfoils:
        dats = [args.raw_dir / w for w in load_airfoil_profiles(args.airfoils)]
        missing = [d.name for d in dats if not d.is_file()]
        if missing:
            raise SystemExit(f"not found in {args.raw_dir}: {missing}")
    elif args.limit: #slices dataset to the first N airfoils if limit is specified
        dats = dats[:args.limit]

    #double loop over airfoils and Reynolds number, creates dictionary of jobs, 
    # note double loop is done with for .. in .. for .. in .. syntax, which is equivalent to a nested loop
    jobs = [
        {"dat": d, "re": re, "alphas": alphas, "xfoil_bin": xfoil_bin,
         "key": (d.name, re)}
        for d in dats for re in args.re #loop over airfoils and Reynolds number, creates dictionary of jobs
    ]
    n_expected = len(jobs) * len(alphas)
    #uses print(f{}) where {} is a placeholder for a variable, and f-strings are used to format the output
    print(f"{len(dats)} airfoils x {len(args.re)} Re = {len(jobs)} jobs, "
          f"{len(alphas)} alphas -> {n_expected} rows expected")
    print(f"{args.executor} pool, {args.workers} workers, N_panels={N_PANELS}, "
          f"timeout {CASE_TIMEOUT_S}s")

    print("preflight...", end=" ", flush=True)
    preflight(xfoil_bin=xfoil_bin,n_panels=N_PANELS)
    print("ok")

    Pool = ThreadPoolExecutor if args.executor == "thread" else ProcessPoolExecutor #uses thread or process pool depending on input argument
    results: dict[tuple, dict] = {} #allocates a dictionary to store results, where the key is a tuple and the value is a dictionary
    t0 = time.perf_counter()
    done = 0

    #remarks that the pool is created with a context manager, which ensures that it is properly cleaned up when the block is exited, 
    #use of with statement ensures that the pool is properly cleaned up when the block is exited, even if an exception occurs
    with Pool(max_workers=args.workers) as ex: 
        #submits all jobs to the executor and stores the future objects in a dictionary, where the key is the future object and the value is the job key
        #futures is a standard Python dictionary that maps future objects to their corresponding job keys. This allows the program to keep track of which job corresponds to which future, 
        # so that when a future completes, the program can retrieve the corresponding job key and use it to store the result in the results dictionary.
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
            if done % 25 == 0 or done == len(jobs): #remember % returns the remainder of a division, so this condition is true every 25 jobs or when all jobs are done
                el = time.perf_counter() - t0
                rate = done / el
                print(f"  {done}/{len(jobs)}  {el:6.1f}s  "
                      f"{rate:5.2f} job/s  eta {(len(jobs)-done)/rate:6.1f}s",
                      flush=True)

    wall = time.perf_counter() - t0

    # ---- assemble in deterministic order ---------------------------------
    row_list, meta_rows = [], []
    errors, hangs, retry_att, retry_rec = [], [], 0, 0

    for j in jobs:
        key = {"airfoil": j["dat"].name, "re": j["re"]}
        res = results.get(j["key"]) #retrieves the result for the current job from the results dictionary using the job's key. If the result is not found, res will be None.

        if res is None or res["error"]:
            tb = res["error"] if res else "missing from results" #stores the error message in tb if res is not None, otherwise it sets tb to "missing from results"
            errors.append((j["key"], tb))
            short = tb.strip().splitlines()[-1][:200] #creates a clean 1-line error message by stripping whitespace, splitting into lines, taking the last line, and truncating to 200 characters
            for a in j["alphas"]:                       # populates the error across all alphas for this job, so the CSV row count is correct and the error is visible in the data
                row_list.append(_row(j, a, error=short))
            meta_rows.append({**key, "error": short}) #** operator unpacks the key dictionary and adds an "error" entry with the short error message to create a new dictionary that is appended to meta_rows
            continue

        meta = res["meta"]
        if meta["timed_out"]:
            hangs.append(j["key"])
        retry_att += meta["n_retry_attempted"]
        retry_rec += meta["n_retry_recovered"]
        #loop over the rows in the result and appends them to row_list using the _row function, which formats the row data into a dictionary with the appropriate keys and values. 
        # The meta information is also included in the row data.
        for r in res["rows"]: 
            row_list.append(_row(j, r["alpha"], core=r, meta=meta))
        meta_rows.append({
            **key, **meta,
            # stderr can be multi-line; flatten so meta.csv stays one record
            # per line and head/cut/grep still work on it., replaces stderr_tail error with shortened version that has newlines replaced 
            # with " | " to keep the meta.csv file one record per line, making it easier to process with command-line tools like head, cut, and grep.
            "stderr_tail": (meta.get("stderr_tail") or "").replace("\n", " | "),
            "error": None,
        })

    #create destination directory if it does not exist, and write the row_list to a CSV file at the specified output path
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if row_list:
        with args.out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row_list[0].keys()))
            w.writeheader()
            w.writerows(row_list)

    meta_path = args.out.with_name(args.out.stem + "_meta.csv")
    if meta_rows:
        #equivalent to unique_keys = set()
        #for m in meta_rows: #iterate for each dictionary in the list meta_rows
        #for k in m: #iterate for each key in the dictionary m
        #unique_keys.add(k)
        #fields = sorted(unique_keys)
        fields = sorted({k for m in meta_rows for k in m})
        #standard csv writing code, opens the meta_path file for writing, creates a csv.DictWriter object with the specified fieldnames, 
        #writes the header row, and writes the rows from meta_rows to the CSV file
        with meta_path.open("w", newline="", encoding="utf-8") as f: 
            w = csv.DictWriter(f, fieldnames=fields, restval="")
            w.writeheader()
            w.writerows(meta_rows)
        print(f"meta -> {meta_path}  ({len(meta_rows)} jobs)")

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
        # Now impossible by construction: errored jobs get placeholder rows.
        # If this fires, the assembly loop is wrong, not a case.
        print(f"\n*** ROW COUNT MISMATCH: {len(row_list)} != {n_expected} ***")
        print("    (assembly bug -- errored jobs are supposed to be padded)")
        return 1

    if errors:
        print(f"\n*** {len(errors)} JOBS RAISED -- rows are padded and flagged "
              f"in the `error` column ***")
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
    #calls main and passes the return value to SystemExit, which is the standard way to exit a Python program with a status code.