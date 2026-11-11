"""
How much faster than XFOIL is the surrogate, for one polar?

    uv run scripts/bench_latency.py                  # XFOIL, then the surrogate at 16 / 2 / 1 threads
    uv run scripts/bench_latency.py --skip-xfoil     # the surrogate only (no XFOIL binary needed)

M5 week 3, decision 6. The same 25 airfoils check_api.py uses, at the five
training Reynolds numbers: 125 polars of 41 angles each (-5 to 15 by 0.5).

  XFOIL      run exactly as the dataset was built (run_batch.py's settings: N=160
             panels, 10 s timeout, cold-start retries on, 3 s each), one sweep at
             a time. Wall time per sweep, process start and retries included.
             XFOIL returns only the angles that converge; the surrogate returns
             all 41. The table says how many XFOIL got.
  surrogate  predict_polar from the .dat file's coordinates: CST fit, five
             networks, the polar. CPU, warm (one polar first, not timed), at each
             thread count in --threads. Cheap hosts give one or two CPUs, so the
             low counts are the ones a visitor gets.

Writes results/m5_latency.md (the table) and results/m5_latency.csv (every timing).
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from airfoil_surrogate.features import DEFAULT_ALPHAS
from airfoil_surrogate.geometry import load_coordinates
from airfoil_surrogate.surrogate import Surrogate, predict_polar
from airfoil_surrogate.xfoil import preflight, resolve_xfoil_bin, run_polar_from_dat
from run_batch import CASE_TIMEOUT_S, N_PANELS, RETRY_TIMEOUT_S

RAW_DIR = Path("data/raw/uiuc")
MANIFEST = Path("configs/airfoils_m2_v2.txt")      # as check_api.py
RE_GRID = [1e5, 3e5, 1e6, 3e6, 1e7]
OUT_MD = Path("results/m5_latency.md")
OUT_CSV = Path("results/m5_latency.csv")


def pick_airfoils(n: int) -> list[str]:
    """The same n airfoils check_api.py picks: evenly spaced through the manifest."""
    names = [ln.strip().removesuffix(".dat") for ln in MANIFEST.read_text().splitlines()
             if ln.strip() and not ln.startswith("#")]
    return names[:: max(1, len(names) // n)][:n]


def re_text(re: float) -> str:
    """1e5, 3e5, 1e6: the grid's values, written the way the notes write them."""
    return f"{re:.0e}".replace("e+0", "e").replace("e+", "e")


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown CPU"


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def time_xfoil(cases, alphas) -> list[dict]:
    xfoil_bin = resolve_xfoil_bin(None)
    preflight(xfoil_bin, n_panels=N_PANELS)            # the dataset's gate: NACA 0012, CL 0.5580
    rows = []
    for k, (name, re) in enumerate(cases, start=1):
        t0 = time.perf_counter()
        res, meta = run_polar_from_dat(RAW_DIR / f"{name}.dat", re, alphas, xfoil_bin=xfoil_bin,
                                       n_panels=N_PANELS, timeout_s=CASE_TIMEOUT_S,
                                       retry_timeout_s=RETRY_TIMEOUT_S)
        rows.append({"what": "xfoil", "threads": np.nan, "airfoil": name, "re": re,
                     "seconds": time.perf_counter() - t0,
                     "converged": sum(r["converged"] for r in res),
                     "timed_out": bool(meta["timed_out"])})
        if k % 25 == 0:
            print(f"  xfoil {k}/{len(cases)}", flush=True)
    return rows


def time_surrogate(cases, alphas, threads: list[int], model_dir: str) -> list[dict]:
    s = Surrogate.load(model_dir, device="cpu")
    coords = {name: load_coordinates(RAW_DIR / f"{name}.dat") for name, _ in cases}
    rows = []
    for n in threads:
        torch.set_num_threads(n)
        name, re = cases[0]
        predict_polar(s, coords[name], re, alphas, name=name)      # warm-up, not timed
        for name, re in cases:
            t0 = time.perf_counter()
            predict_polar(s, coords[name], re, alphas, name=name)
            rows.append({"what": "surrogate", "threads": n, "airfoil": name, "re": re,
                         "seconds": time.perf_counter() - t0,
                         "converged": len(alphas), "timed_out": False})
        print(f"  surrogate, {n} threads: done", flush=True)
    return rows


def report(df: pd.DataFrame, n_airfoils: int, threads_default: int) -> str:
    alphas = len(DEFAULT_ALPHAS)
    n_cases = n_airfoils * len(RE_GRID)
    xf = df[df["what"] == "xfoil"]
    sg = df[df["what"] == "surrogate"]
    xf_median = xf["seconds"].median() if len(xf) else np.nan

    lines = [
        "# M5 — latency: the surrogate against XFOIL, one polar",
        "",
        f"{date.today().isoformat()}, commit {git_commit()}. {cpu_name()}, "
        f"{os.cpu_count()} logical CPUs (torch's default: {threads_default} threads), "
        f"{platform.system()} {platform.release()}; torch {torch.__version__}.",
        "",
        f"{n_airfoils} airfoils (as `check_api.py`) × {len(RE_GRID)} Re "
        f"({', '.join(re_text(r) for r in RE_GRID)}) = {n_cases} polars of {alphas} angles, "
        "−5° to 15° by 0.5°. One polar at a time.",
        "",
        "| | median per polar | p90 | speed-up vs XFOIL (medians) |",
        "|---|---|---|---|",
    ]
    if len(xf):
        lines.append(f"| XFOIL 6.99, N={N_PANELS}, retries on (the dataset's settings) | "
                     f"{xf_median:.3f} s | {xf['seconds'].quantile(0.9):.3f} s | 1× |")
    for n, g in sg.groupby("threads", sort=False):
        med = g["seconds"].median()
        ratio = f"{xf_median / med:.0f}×" if len(xf) else "—"
        lines.append(f"| surrogate, CPU, {int(n)} thread{'s' if n > 1 else ''} | "
                     f"{1e3 * med:.1f} ms | {1e3 * g['seconds'].quantile(0.9):.1f} ms | {ratio} |")

    if len(xf):
        conv = xf["converged"].sum() / (len(xf) * alphas)
        lines += [
            "",
            f"XFOIL returned {100 * conv:.1f} % of the requested angles (the surrogate returns "
            f"all of them); {int(xf['timed_out'].sum())} of {len(xf)} sweeps hit the "
            f"{CASE_TIMEOUT_S:g} s timeout. XFOIL's time includes starting the process and the "
            "cold-start retries, as in the dataset build.",
            "",
            "XFOIL by Reynolds number:",
            "",
            "| Re | median per polar | angles converged |",
            "|---|---|---|",
        ]
        for re, g in xf.groupby("re"):
            lines.append(f"| {re_text(re)} | {g['seconds'].median():.3f} s | "
                         f"{100 * g['converged'].sum() / (len(g) * alphas):.0f} % |")
    lines += ["", "Every timing: `results/m5_latency.csv`. Rerun: `uv run scripts/bench_latency.py`.", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25, help="airfoils, spaced through the manifest")
    ap.add_argument("--threads", type=int, nargs="+", default=None,
                    help="thread counts for the surrogate (default: torch's default, 2, 1)")
    ap.add_argument("--model-dir", default="models/mlp_tuned_v2")
    ap.add_argument("--skip-xfoil", action="store_true")
    args = ap.parse_args()

    threads_default = torch.get_num_threads()
    threads = list(dict.fromkeys(args.threads or [threads_default, 2, 1]))   # no repeats
    names = pick_airfoils(args.n)
    cases = [(name, re) for name in names for re in RE_GRID]
    alphas = np.asarray(DEFAULT_ALPHAS)
    print(f"{len(names)} airfoils × {len(RE_GRID)} Re = {len(cases)} polars; "
          f"surrogate at {threads} threads")

    rows = []
    if not args.skip_xfoil:
        t0 = time.perf_counter()
        rows += time_xfoil(cases, alphas)
        print(f"  xfoil: {time.perf_counter() - t0:.0f} s in all")
    rows += time_surrogate(cases, alphas, threads, args.model_dir)

    df = pd.DataFrame(rows)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    text = report(df, len(names), threads_default)
    OUT_MD.write_text(text)
    print()
    print(text)


if __name__ == "__main__":
    main()
