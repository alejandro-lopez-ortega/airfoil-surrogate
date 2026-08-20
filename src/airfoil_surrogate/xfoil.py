"""Driving XFOIL from Python.

One XFOIL process per (airfoil, Reynolds) sweep, in its own temp directory,
with a timeout that leaves nothing behind. Results come from a PACC polar
file rather than stdout, because the polar file has one clean row per
CONVERGED alpha -- which makes the absent alphas your convergence label.

Two entry points:

    run_polar_from_dat("data/raw/uiuc/n0012.dat", 1e6, alphas, xfoil_bin=...)
    run_polar_naca("0012", 1e6, alphas, xfoil_bin=...)

Both return (rows, meta). `rows` has exactly one entry per REQUESTED alpha,
converged or not -- cases are never silently dropped.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

AF_FILENAME = "af.dat"
POLAR_FILENAME = "polar.txt"

COEFF_KEYS = ("cl", "cd", "cdp", "cm", "top_xtr", "bot_xtr", "top_itr", "bot_itr")


# --------------------------------------------------------------------------
# keystrokes
# --------------------------------------------------------------------------

def build_keystrokes(
    *,
    geometry: str,
    re: float,
    a_start: float,
    a_end: float,
    a_step: float,
    mach: float = 0.0,
    iters: int = 200,
    polar_file: str = POLAR_FILENAME,
) -> str:
    """Assemble the XFOIL command sequence.

    `geometry` is a block of one or more commands that leaves an airfoil
    loaded -- "LOAD af.dat\\nPANE" for a file, "NACA 0012" for an internally
    generated section.

    THE BLANK LINES ARE LOAD-BEARING. In order:
      * after PLOP/G      -- exits the plotting sub-menu
      * after the polar filename -- declines the optional polar DUMP file
      * two before QUIT   -- backs out of OPER, then out of the top menu
    A missing blank line makes XFOIL sit at a prompt forever. It does not
    error. That is what the timeout in `run_polar` is for.
    """
    return f"""\
PLOP
G

{geometry}
OPER
VISC {re}
MACH {mach}
ITER {iters}
PACC
{polar_file}

ASEQ {a_start} {a_end} {a_step}


QUIT
"""


# --------------------------------------------------------------------------
# geometry preparation
# --------------------------------------------------------------------------

def _sanitize_dat(src: Path, dst: Path) -> dict[str, Any]:
    """Copy a UIUC .dat into the working directory, defusing XFOIL's quirks.

    Two fixes, both silent-corruption paths rather than crashes:

    1. A name line beginning with T or F is read by the Fortran runtime as a
       LOGICAL, which defeats LOAD's name detection and produces a garbage
       airfoil with no error message. 98 of the 1,665 UIUC files are affected,
       including the entire Wortmann FX family. Prefixing with '_' fixes it.
    2. '#' comment lines can appear anywhere in a UIUC file, not just at the
       top. XFOIL tolerates them, but stripping them removes a variable.

    Writing with '\\n' also normalises the CRLF endings on the way through.
    """
    lines = src.read_text(encoding="utf-8", errors="replace").splitlines()
    kept = [ln for ln in lines if not ln.lstrip().startswith("#")]

    renamed = False
    if kept and kept[0].strip() and kept[0].strip()[0].upper() in ("T", "F"):
        kept[0] = "_" + kept[0].lstrip()
        renamed = True

    dst.write_text("\n".join(kept) + "\n", encoding="utf-8")
    return {
        "name_sanitized": renamed,
        "comments_stripped": len(lines) - len(kept),
    }


# --------------------------------------------------------------------------
# polar parsing
# --------------------------------------------------------------------------

def _parse_polar_file(polar_path: Path) -> dict[float, dict[str, float]]:
    """Parse a PACC polar file into {rounded_alpha: {coefficients}}.

    Anchors on the dashed separator line rather than counting header lines,
    so it survives version differences and odd airfoil names.

    Returns {} for any file that doesn't exist, is empty, or has no data --
    all of which are normal outcomes, not errors.
    """
    if not polar_path.exists() or polar_path.stat().st_size == 0:
        return {}

    lines = polar_path.read_text(encoding="utf-8", errors="ignore").splitlines()

    sep_idx = next(
        (i for i, ln in enumerate(lines)
         if set(ln.strip()) <= set("- ") and "-" in ln),
        None,
    )
    if sep_idx is None:
        return {}

    out: dict[float, dict[str, float]] = {}
    for line in lines[sep_idx + 1:]:
        parts = line.split()
        # XFOIL 6.99 writes 9 columns; older builds write 7 (no Top/Bot_Itr).
        if len(parts) < 7:
            continue
        try:
            values = [float(p) for p in parts[:9]]
        except ValueError:
            continue
        alpha = round(values[0], 3)
        row = dict(zip(COEFF_KEYS, values[1:]))
        out[alpha] = row
    return out


# --------------------------------------------------------------------------
# the runner
# --------------------------------------------------------------------------

def run_polar(
    *,
    geometry: str,
    re: float,
    alphas,
    xfoil_bin: str | Path,
    prepare: Callable[[Path], dict[str, Any]] | None = None,
    mach: float = 0.0,
    iters: int = 200,
    timeout_s: float = 90.0,
) -> tuple[list[dict], dict]:
    """Run one alpha sweep. Returns (rows, meta).

    `prepare`, if given, is called with the temp directory before XFOIL runs
    and returns metadata. That is where file-based geometry writes its
    af.dat. Keeping it a callback means this function never needs to know
    whether a file is involved.

    Never raises on a failed case. A timeout, a crash, a garbage airfoil and
    a fully converged sweep all return the same shape; the difference is in
    the flags.
    """
    alphas_arr = np.asarray(alphas, dtype=float)
    if alphas_arr.size == 0:
        raise ValueError("alphas cannot be empty")

    a_start = float(alphas_arr[0])
    a_end = float(alphas_arr[-1])
    a_step = (
        float((alphas_arr[-1] - alphas_arr[0]) / (len(alphas_arr) - 1))
        if len(alphas_arr) > 1
        else 0.0
    )

    meta: dict[str, Any] = {
        "geometry": geometry.replace("\n", " ; "),
        "re": re,
        "mach": mach,
        "iters": iters,
        "n_requested": int(alphas_arr.size),
        "xfoil_bin": str(xfoil_bin),
    }

    with tempfile.TemporaryDirectory() as cwd:
        cwd_path = Path(cwd)
        polar_path = cwd_path / POLAR_FILENAME

        if prepare is not None:
            meta.update(prepare(cwd_path))

        keystrokes = build_keystrokes(
            geometry=geometry,
            re=re,
            a_start=a_start,
            a_end=a_end,
            a_step=a_step,
            mach=mach,
            iters=iters,
            polar_file=POLAR_FILENAME,
        )

        # GFORTRAN_UNBUFFERED_ALL: a pipe makes the Fortran runtime switch from
        # line to block buffering, so a crash discards whatever is still in the
        # buffer. Cheap insurance even though results come from the polar file.
        env = {**os.environ, "GFORTRAN_UNBUFFERED_ALL": "y"}

        timed_out = False
        t0 = time.perf_counter()

        # start_new_session gives XFOIL its own process group, so a timeout can
        # kill the group rather than just the direct child.
        proc = subprocess.Popen(
            [str(xfoil_bin)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=cwd,
            env=env,
            start_new_session=True,
        )
        try:
            _, stderr = proc.communicate(input=keystrokes, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass                      # died between the timeout and the kill
            _, stderr = proc.communicate()  # reap, so no zombie is left

        runtime = time.perf_counter() - t0

        # Must happen inside the `with`: the temp dir goes away on exit.
        converged = _parse_polar_file(polar_path)

    # The exit code is deliberately recorded but NOT used to decide success.
    # This build can die on the way out having written a complete polar.
    meta.update({
        "exit_code": proc.returncode,
        "timed_out": timed_out,
        "runtime_s": round(runtime, 3),
        "n_converged": len(converged),
        "stderr_tail": (stderr or "")[-500:],
    })

    rows: list[dict[str, Any]] = []
    for alpha in alphas_arr:
        key = round(float(alpha), 3)   # same rounding as the parser, or nothing matches
        hit = converged.get(key)
        row: dict[str, Any] = {"alpha": float(alpha), "converged": hit is not None}
        for k in COEFF_KEYS:
            row[k] = hit[k] if hit is not None else float("nan")
        rows.append(row)

    return rows, meta


# --------------------------------------------------------------------------
# entry points
# --------------------------------------------------------------------------

def run_polar_from_dat(dat_path: str | Path, re: float, alphas, **kwargs):
    """Sweep an airfoil read from a .dat file."""
    dat_path = Path(dat_path).resolve()

    def prepare(cwd: Path) -> dict[str, Any]:
        info = _sanitize_dat(dat_path, cwd / AF_FILENAME)
        return {"dat_path": str(dat_path), "source": dat_path.name, **info}

    # PANE re-panels onto XFOIL's standard ~160-point distribution. Without it
    # the analysis partly encodes each file's digitisation quality rather than
    # its shape -- UIUC point counts run from ~30 to ~660.
    return run_polar(
        geometry=f"LOAD {AF_FILENAME}\nPANE",
        re=re, alphas=alphas, prepare=prepare, **kwargs
    )


def run_polar_naca(designation: str, re: float, alphas, **kwargs):
    """Sweep an internally generated NACA section, e.g. "0012".

    No file, no sanitising, no PANE -- XFOIL's generator already produces
    good paneling. This is the reference path: it exercises the binary and
    the subprocess plumbing ONLY, so when it fails you know the parser and
    the file handling are not to blame.
    """
    return run_polar(
        geometry=f"NACA {designation}", re=re, alphas=alphas, **kwargs
    )


def preflight(xfoil_bin: str | Path, *, tol: float = 0.002) -> None:
    """Abort a batch unless NACA 0012 at Re=1e6, alpha=5 gives CL = 0.5580.

    Run this before every batch. A run that starts wrong produces hundreds of
    plausible-looking rows, and you will not notice until the model does.
    """
    rows, meta = run_polar_naca("0012", 1e6, [5.0], xfoil_bin=xfoil_bin)
    if not rows[0]["converged"]:
        raise RuntimeError(f"preflight: alpha=5 did not converge. meta={meta}")
    cl = rows[0]["cl"]
    if abs(cl - 0.5580) > tol:
        raise RuntimeError(f"preflight: CL={cl:.4f}, expected 0.5580 +/- {tol}")


if __name__ == "__main__":
    import sys

    bin_path = sys.argv[1] if len(sys.argv) > 1 else "xfoil"
    alphas = np.arange(0.0, 6.5, 1.0)

    rows, meta = run_polar_naca("0012", 1e6, alphas, xfoil_bin=bin_path)
    print("internal NACA 0012:", meta["n_converged"], "/", meta["n_requested"])
    for r in rows:
        print(f"  a={r['alpha']:6.2f}  CL={r['cl']:8.4f}  CD={r['cd']:9.5f}  {r['converged']}")
    

