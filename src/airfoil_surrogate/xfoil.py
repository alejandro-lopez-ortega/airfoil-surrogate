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

--- 2026-08-21: what changed and why ---

1. ALPHA PARTITIONING. The sweep is split at zero and marched OUTWARD:
   ASEQ over the non-negative alphas, INIT, ASEQ over the negatives in
   descending order. No point inherits a boundary-layer state from 20 deg
   away. Verified: PACC keeps accumulating across INIT.

2. THE ALPHA ARRAY IS THE CONTRACT. The old code reconstructed
   (a_start, a_end, a_step) from the array and handed those to XFOIL. That
   round-trip is lossy for a non-uniform grid: XFOIL would compute a
   DIFFERENT set of alphas than the ones the parser then looks up, every key
   would miss, and the result is 100% non-convergence with exit code 0.
   `_aseq` now raises on a non-uniform segment instead.

3. COLD-START RETRY. Measured, not assumed: on e423 the marched and
   cold-started solutions at alpha=8.0 and 9.0 agree to 5 decimals, INCLUDING
   the 9.0 that was marched through a failed 8.5. Warm-start path affects
   WHETHER XFOIL converges, not WHAT it converges to. So a cold-start retry
   is a label correction that costs nothing in consistency.

4. PANEL COUNT IS EXPLICIT. Measured on e423: N=160 -> CL(8.0)=1.8422 vs
   N=200 -> CL(8.4220... ) differ by ~0.6%, same sign at both alphas. That is
   truncation error, not noise. Panel count therefore CANNOT vary within a
   dataset, and must never be used as a retry lever -- a recovered point at a
   different N would carry a systematic offset correlated with difficulty.
   One N for the whole run, chosen by the convergence study.
"""

from __future__ import annotations

import os
import signal
import subprocess
import tempfile
import time
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

AF_FILENAME = "af.dat"
POLAR_FILENAME = "polar.txt"

# Session K decision, 2026-08-21. Fixed for the entire M2 dataset: N=160 gave
# 0/20 hangs against 3/20 at N=200/260/320, truncation error is 0.07% of the
# CL range, and it is the value the preflight 0.5580 reference was measured at.
# Never varied within a dataset, never used as a retry lever.
N_PANELS_DEFAULT = 160

# Top_Itr / Bot_Itr in the PACC header are NOT iteration counts. They are the
# transition NODE INDICES: Bot_Itr reads 160.0 at N=160 and 200.0 at N=200,
# tracking the panel count exactly, and pairs with Bot_Xtr = 1.0 (transition
# at the trailing edge = last node). Renamed on that evidence 2026-08-21.
COEFF_KEYS = ("cl", "cd", "cdp", "cm", "top_xtr", "bot_xtr",
              "top_trans_idx", "bot_trans_idx")

#hardcoded critical amplification factor for boundary layer transition
NCRIT = 9

def resolve_xfoil_bin(cli_value: str | os.PathLike | None = None) -> Path:
    """CLI arg > XFOIL_BIN env > configs/paths.toml. One resolver, one truth.

    The TOML is looked up relative to the CWD first, then to the repo root, so
    this works whether you run from the repo or from somewhere else.
    """
    if cli_value:
        return Path(cli_value).expanduser() #expanduser so ~ works on the CLI, expands user's home directory
    if env := os.environ.get("XFOIL_BIN"):
        return Path(env).expanduser()
    here = Path("configs/paths.toml")
    root = Path(__file__).resolve().parents[2] / "configs" / "paths.toml"
    for cfg in (here, root):
        if cfg.is_file():
            with cfg.open("rb") as f:
                return Path(tomllib.load(f)["xfoil_bin"]).expanduser()
    raise SystemExit("No XFOIL binary configured. Set XFOIL_BIN or configs/paths.toml.")

#load_airfoil_profiles reads a configuration file containing airfoil profile filenames, ignoring whitespace and comments. 
# It returns a list of valid profile filenames.
def load_airfoil_profiles(config_path: Path) -> list[str]:
    """Reads profile filenames from config file, ignoring whitespace and trailing comments."""
    profiles = []
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found at: {config_path}")

    with config_path.open("r") as f:
        for line in f:
            # Strip trailing comments (everything after '#') and whitespace
            clean_line = line.split("#")[0].strip()
            if clean_line:  # Ignore empty lines
                profiles.append(clean_line)

    return profiles
# --------------------------------------------------------------------------
# alpha handling
# --------------------------------------------------------------------------

def partition_alphas(alphas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split an alpha grid into the two sweeps, each in MARCH order.

    up:   non-negative, ascending  (0 -> +15)
    down: negative, descending     (-0.5 -> -5)

    Both sweeps start near zero, where XFOIL converges most easily, and march
    toward the extremes. Returned in the order XFOIL will visit them, which is
    also the order the retry cascade walks.
    """
    a = np.asarray(alphas, dtype=float)
    up = np.sort(a[a >= 0])
    down = np.sort(a[a < 0])[::-1]
    return up, down


def _aseq(seg: np.ndarray) -> str:
    """One XFOIL command for one uniformly-spaced segment, in march order.

    ASEQ with a zero delta produces NO POINTS AND NO ERROR -- verified by hand
    2026-08-21 with `ASEQ 8.5 8.5 0`. A single-point segment must therefore use
    ALFA. This branch is what the cold-start retry and `preflight` both hit.
    """
    if seg.size == 1:
        return f"ALFA {seg[0]:.4f}"
    d = np.diff(seg)
    if not np.allclose(d, d[0], atol=1e-9):
        # A non-uniform grid cannot be expressed as one ASEQ. Fail loudly here
        # rather than silently computing alphas the parser will never match.
        # When M2 wants a finer grid near stall, emit a run of ALFA lines --
        # PACC accumulates from ALFA exactly as it does from ASEQ.
        raise ValueError(f"non-uniform alpha segment: {seg}")
    return f"ASEQ {seg[0]:.4f} {seg[-1]:.4f} {d[0]:.4f}"


def _pane_block(n_panels: int | None) -> str:
    """Repaneling commands, to be issued AFTER the airfoil is loaded.

    PPAR only changes the parameter; PANE applies it. The two blank lines back
    out of the PPAR sub-menu (it re-prompts "Change what?" after the change and
    again after showing the resulting parameters).
    """
    if n_panels is None:
        return "PANE"
    return f"PPAR\nN {int(n_panels)}\n\n\nPANE"


# --------------------------------------------------------------------------
# keystrokes
# --------------------------------------------------------------------------

def build_keystrokes(
    *,
    geometry: str,
    re: float,
    alphas: np.ndarray,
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
    up, down = partition_alphas(alphas)

    blocks: list[str] = []
    
    if up.size:
        #Writes ASEQ <start> <end> <step> for the non-negative alphas, in ascending order.
        blocks.append(_aseq(up))
    if down.size:
        if blocks:
            #Writes INIT so XFOIL starts the negative sweep with a clean boundary layer state, 
            # rather than inheriting the state from the last non-negative alpha.
            blocks.append("INIT")   # only BETWEEN sweeps, never before the first
        #Writes ASEQ <start> <end> <step> for the negative alphas, in descending order.
        blocks.append(_aseq(down))
    sweeps = "\n".join(blocks)
#sweeps stitches the blocks together with newlines, so the final command sequence is a single string that can be sent to XFOIL as input.
#return is sweep embedded with preamble and postamble, including PLOP/G to exit the plotting sub-menu, the geometry commands to load the airfoil, 
# the Reynolds number, Mach number, iteration count, critical amplification factor, polar file name, and the sweeps of alphas.

#2026/09/10 Added VPAR N9 sets the critical amplification factor to 9 for predicting boundary layer transition. 
# This is a common setting in XFOIL to improve the accuracy of transition prediction, 
# especially for airfoils with laminar flow characteristics.
    return f"""\
PLOP
G

{geometry}
OPER
VISC {re}
MACH {mach}
ITER {iters}
VPAR
N {NCRIT}

PACC
{polar_file}

{sweeps}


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
    #locates the first line that consists only of dashes and spaces, which is the separator line in the polar file. 
    # The index of this line is stored in sep_idx. If no such line is found, sep_idx will be None.
    sep_idx = next(
        (i for i, ln in enumerate(lines)
         if set(ln.strip()) <= set("- ") and "-" in ln),
        None,
    )
    if sep_idx is None:
        return {}
    #define out as an empty dictionary that will be populated with the parsed data from the polar file. 
    # The keys of this dictionary will be the rounded alpha values, and the values will be dictionaries 
    # containing the corresponding coefficients.
    out: dict[float, dict[str, float]] = {}
    #loops over the lines in the polar file starting from the line after the separator line (sep_idx + 1) to the end of the file.
    for line in lines[sep_idx + 1:]:
        #splits the line into individual parts (columns) based on whitespace and stores them in the list parts.
        parts = line.split()
        # XFOIL 6.99 writes 9 columns; older builds write 7 (no transition idx).
        if len(parts) < 7:
            continue
        #converts the first 9 parts of the line to floats and stores them in the list values. 
        # If any of the parts cannot be converted to a float, a ValueError will be raised, and the loop will continue to the next line.
        try: 
            values = [float(p) for p in parts[:9]]
        except ValueError:
            continue
        #alpha is the first value in the values list, rounded to 3 decimal places. 
        # This is done to ensure that the alpha values are consistent and can be used as keys in the out dictionary.
        alpha = round(values[0], 3)
        #zip pairs the COEFF_KEYS tuple with the values list (excluding the first value, which is alpha) to create a dictionary of coefficients for the current alpha.
        #dict converts the zipped pairs into a dictionary, where each key from COEFF_KEYS is associated with its corresponding value from values[1:].
        # This dictionary is then stored in the out dictionary with the rounded alpha as the key.
        row = dict(zip(COEFF_KEYS, values[1:]))
        out[alpha] = row
    return out


# --------------------------------------------------------------------------
# subprocess plumbing
# --------------------------------------------------------------------------

def _invoke(
    keystrokes: str,
    *,
    cwd: str,
    xfoil_bin: str | Path,
    timeout_s: float,
    _debug_hang: bool = False,
) -> dict[str, Any]:
    """One XFOIL process. Never raises. Shared by the sweep and the retries.

    `_debug_hang` is a TEST HOOK, not part of the API. It exists so the
    timeout test drives this function's real kill path instead of
    reimplementing it.
    """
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
        if _debug_hang:
            # Never write stdin and never close it: XFOIL sits at its first
            # prompt forever, which is the real hang mode -- a missing blank
            # line in the keystroke template leaves it waiting on input
            # exactly like this. wait() rather than communicate() so the pipe
            # stays open; XFOIL's banner is 1-2 KB, well under the 64 KB pipe
            # buffer, so the child cannot block on a full stdout and deadlock
            # us before the timeout fires.
            proc.wait(timeout=timeout_s)
            stderr = ""
        else:
            _, stderr = proc.communicate(input=keystrokes, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass                      # died between the timeout and the kill
        _, stderr = proc.communicate()  # reap, so no zombie is left

    return {
        "exit_code": proc.returncode,
        "timed_out": timed_out,
        "runtime_s": time.perf_counter() - t0,
        "stderr_tail": (stderr or "")[-500:],
    }


# --------------------------------------------------------------------------
# retry planning
# --------------------------------------------------------------------------

def _failure_runs(seg: np.ndarray, converged: dict[float, Any]) -> list[list[float]]:
    """Contiguous runs of non-converged alphas within one sweep, in march order.

    Grouping into runs is what bounds the cost. An airfoil that converges
    nowhere has ONE run per direction, so it gets one retry, fails it, and
    stops -- fx79w470a never burns 34 s twice. An airfoil with two isolated
    dropouts has two runs, and the second is not suppressed by the first.
    """
    runs: list[list[float]] = []
    cur: list[float] = []
    for a in seg:
        if round(float(a), 3) in converged:
            if cur:
                runs.append(cur)
                cur = []
        else:
            cur.append(float(a))
    if cur:
        runs.append(cur)
    return runs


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
    n_panels: int | None = None,
    timeout_s: float = 90.0,
    retry: bool = True,
    retry_timeout_s: float = 15.0,
    _debug_hang: bool = False,
) -> tuple[list[dict], dict]:
    """Run one alpha sweep, then cold-start retry the isolated failures.

    `prepare`, if given, is called with the temp directory before XFOIL runs
    and returns metadata. That is where file-based geometry writes its
    af.dat. Keeping it a callback means this function never needs to know
    whether a file is involved.

    Never raises on a failed case. A timeout, a crash, a garbage airfoil and
    a fully converged sweep all return the same shape; the difference is in
    the flags.

    RETRY CASCADE. Within each sweep direction, for each contiguous run of
    failures: cold-start the FIRST failed alpha in march order. If it
    converges, advance to the next alpha in that run and cold-start it too.
    Stop the run at the first cold-start failure -- that alpha has now failed
    from a marched path AND a clean one, which is as close to a property of
    (airfoil, alpha, Re) as this costs.

    Retries use the SAME n_panels and the SAME iters as the sweep. Panel count
    is not a retry lever: repaneling shifts CL by ~0.6% (measured on e423), so
    a point recovered at a different N would carry a systematic offset
    correlated with difficulty. Cold-starting changes only the initial guess,
    and is known to reproduce marched values to 5 decimals.
    """
    alphas_arr = np.asarray(alphas, dtype=float)
    if alphas_arr.size == 0:
        raise ValueError("alphas cannot be empty")

    meta: dict[str, Any] = {
        "geometry": geometry.replace("\n", " ; "),
        "re": re,
        "mach": mach,
        "iters": iters,
        "ncrit": NCRIT,
        "n_panels": n_panels,
        "n_requested": int(alphas_arr.size),
        # min/max rather than [0]/[-1] so they stay true for an unsorted input.
        # a_step is deliberately NOT recorded: it is only meaningful for a
        # uniform grid, and a stale value would look authoritative.
        "alpha_min": float(alphas_arr.min()),
        "alpha_max": float(alphas_arr.max()),
        "xfoil_bin": str(xfoil_bin),
    }
    #partition the alphas into two segments: non-negative (up) and negative (down)
    up, down = partition_alphas(alphas_arr)

    #enter context manager that creates a temporary directory and assigns its path to cwd. 
    # The directory is automatically deleted when the block is exited.
    with tempfile.TemporaryDirectory() as cwd: 
        cwd_path = Path(cwd)

        #calls sanitize_dat to copy the .dat file into the temp directory and returns info about any modifications made to the file.
        #updates meta with the dictionary returned by prepare, which includes the path to the .dat file and any other relevant information.
        if prepare is not None:
            meta.update(prepare(cwd_path))

        # ---- main sweep -------------------------------------------------
        #builds the keystrokes for the XFOIL process using the provided geometry, Reynolds number, alphas, Mach number, iteration count, and polar file name. 
        # The keystrokes are a string of commands that will be sent to the XFOIL process.
        keystrokes = build_keystrokes(
            geometry=geometry, re=re, alphas=alphas_arr,
            mach=mach, iters=iters, polar_file=POLAR_FILENAME,
        )
        #_debug_hang` is a test hook for the timeout path and is not part of the
        # API. It is passed only to the main sweep, never to the retries.
        run_info = _invoke(keystrokes, cwd=cwd, xfoil_bin=xfoil_bin,
            timeout_s=timeout_s, _debug_hang=_debug_hang)

        # Must happen inside the `with`: the temp dir goes away on exit.
        #_parse_polar_file only returns the alphas that converged, along with their corresponding coefficients.
        converged = _parse_polar_file(cwd_path / POLAR_FILENAME)
        #assign march to via (new dictionary) wiht key: alpha that converged during the main sweep. This indicates that these alphas were successfully computed during the initial run of XFOIL.
        #example: via is now: {-2.0: "march", 0.0: "march"}
        via = {a: "march" for a in converged}

        # ---- retry cascade ----------------------------------------------
        n_attempted = 0
        n_recovered = 0
        retry_runtime = 0.0
        retry_timeouts = 0

        if retry and not run_info["timed_out"]:
            attempt = 0
            #loop over the two segments of alphas: up (non-negative) and down (negative)
            for seg in (up, down):
                #loop over the contiguous runs of non-converged alphas within the current segment. 
                # Each run is a list of alphas that did not converge during the main sweep.
                for run in _failure_runs(seg, converged):
                    #loop over each alpha in the current run of non-converged alphas.
                    for alpha in run:
                        attempt += 1
                        n_attempted += 1
                        polar_r = f"polar_retry_{attempt}.txt"

                        # Single alpha -> _aseq emits ALFA, not a zero-delta
                        # ASEQ. No INIT needed: a fresh process is a cold start.
                        #build keystroke for a single alpha retry
                        ks = build_keystrokes(
                            geometry=geometry, re=re,
                            alphas=np.array([alpha]),
                            mach=mach, iters=iters, polar_file=polar_r,
                        )
                        info = _invoke(ks, cwd=cwd, xfoil_bin=xfoil_bin,
                                       timeout_s=retry_timeout_s)
                        #accumulate the runtime of the retry attempts and count the number of timeouts that occurred during the retries.
                        retry_runtime += info["runtime_s"]
                        if info["timed_out"]:
                            retry_timeouts += 1
                        #parse the polar file generated by the retry attempt to check if the alpha converged during the retry.
                        hit = _parse_polar_file(cwd_path / polar_r)
                        key = round(float(alpha), 3)
                        #if converged (key present in hit since hit only stores converged alphas), update the converged dictionary with the coefficients 
                        # from the retry attempt, mark the alpha as recovered via "cold_retry", and increment the count of recovered alphas.
                        if key in hit:
                            #this adds a new entry to the converged dictionary with the key being the rounded alpha value and the 
                            # value being the corresponding coefficients from the hit dictionary.
                            converged[key] = hit[key]
                            #update the via dictionary to indicate that this alpha was recovered through a cold-start retry.
                            via[key] = "cold_retry"
                            n_recovered += 1
                        else:
                            break   # stop THIS run over this segment, it allows to move to the other segment

    #update meta for the run with information provided by run_info and the retry cascade
    meta.update({
        # The exit code is deliberately recorded but NOT used to decide
        # success. This build can die on the way out having written a
        # complete polar.
        "exit_code": run_info["exit_code"],
        "timed_out": run_info["timed_out"],
        "runtime_s": round(run_info["runtime_s"], 3),
        "retry_runtime_s": round(retry_runtime, 3),
        "n_converged": len(converged),
        "n_retry_attempted": n_attempted,
        "n_retry_recovered": n_recovered,
        "n_retry_timeouts": retry_timeouts,
        "stderr_tail": run_info["stderr_tail"],
    })

    #iterate over the requested alphas in the intended order and build a list of dictionaries (rows) containing the results for each alpha.
    rows: list[dict[str, Any]] = []
    for alpha in alphas_arr:
        key = round(float(alpha), 3)   # same rounding as the parser, or nothing matches
        #find the dictionary of coefficients for the current alpha key
        hit = converged.get(key)
        row: dict[str, Any] = {
            "alpha": float(alpha),
            # Per-row now: one invocation spans both directions.
            "sweep": "up" if alpha >= 0 else "down",
            "converged": hit is not None, #if hit is None, then it didn't converge, otherwise it did
            "converged_via": via.get(key),   # "march" | "cold_retry" | None
            "n_panels": n_panels,
        }
        #add coefficient values to the row dictionary for each converged alpha, otherwise set them to NaN. 
        # This ensures that the row has a consistent structure regardless of convergence.
        for k in COEFF_KEYS:
            # .get, not [k]: a 7-column polar from an older build parses fine
            # but lacks the transition indices, and a KeyError here would break
            # this function's promise never to raise on a SUCCESSFUL case.
            row[k] = hit.get(k, float("nan")) if hit is not None else float("nan")
        rows.append(row)

    return rows, meta


# --------------------------------------------------------------------------
# entry points
# --------------------------------------------------------------------------

def run_polar_from_dat(dat_path: str | Path, re: float, alphas,
                       *, n_panels: int | None = None, **kwargs):
    """Sweep an airfoil read from a .dat file."""
    dat_path = Path(dat_path).resolve() #resolve absolute path, so the temp dir can find it

    def prepare(cwd: Path) -> dict[str, Any]:
        #sanitize_dat copies the .dat file into the temp directory and returns info about any modifications made to the file. 
        # The ** operator unpacks the dictionary returned by _sanitize_dat into the new dictionary being returned by prepare.
        info = _sanitize_dat(dat_path, cwd / AF_FILENAME) 
        return {"dat_path": str(dat_path), "source": dat_path.name, **info}

    # PANE re-panels onto XFOIL's standard distribution. Without it the
    # analysis partly encodes each file's digitisation quality rather than its
    # shape -- UIUC point counts run from ~30 to ~660.
    #return here returns the result of run_polar : [rows, meta]
    #_pane_block(n_panels) returns the string of commands to set the number of panels and apply it, 
    # or just "PANE" if n_panels is None. This is appended to the LOAD command to ensure the airfoil is 
    # loaded and paneling is applied before running the polar analysis.
    return run_polar(
        geometry=f"LOAD {AF_FILENAME}\n{_pane_block(n_panels)}", 
        re=re, alphas=alphas, prepare=prepare, n_panels=n_panels, **kwargs
    )


def run_polar_naca(designation: str, re: float, alphas,
                   *, n_panels: int | None = None, **kwargs):
    """Sweep an internally generated NACA section, e.g. "0012".

    No file and no sanitising. This is the reference path: it exercises the
    binary and the subprocess plumbing ONLY, so when it fails you know the
    parser and the file handling are not to blame.
    """
    geom = f"NACA {designation}"
    if n_panels is not None:
        geom += f"\n{_pane_block(n_panels)}"
    return run_polar(
        geometry=geom, re=re, alphas=alphas, n_panels=n_panels, **kwargs
    )


def preflight(xfoil_bin: str | Path, *, tol: float = 0.002,
              n_panels: int | None = None) -> None:
    """Abort a batch unless NACA 0012 at Re=1e6 gives CL(5 deg) = 0.5580.

    Run this before every batch. A run that starts wrong produces hundreds of
    plausible-looking rows, and you will not notice until the model does.

    Sweeps [4, 5] rather than [5] alone so the check exercises ASEQ, which is
    what the batch actually uses. A single-alpha preflight would only ever
    test the ALFA path.

    Measured 2026-09-08: CL(5 deg) = 0.5580 at BOTH XFOIL's default paneling
    and an explicit N=160, identical to 4 dp. Confirms Session K -- 0.5580 IS
    the N=160 value. Pass n_panels=N so the gate also exercises PPAR/PANE,
    which is the block every production job depends on.
    """
    rows, meta = run_polar_naca("0012", 1e6, [4.0, 5.0], xfoil_bin=xfoil_bin,
                                n_panels=n_panels, retry=False)
    #search the rows for the one with alpha=5.0, using a generator expression and next()
    #next stops at the first match, so it is efficient. The abs() < 1e-9 is a tolerance for floating-point comparison.
    row5 = next(r for r in rows if abs(r["alpha"] - 5.0) < 1e-9)
    if not row5["converged"]:
        raise RuntimeError(f"preflight: alpha=5 did not converge. meta={meta}")
    cl = row5["cl"]
    if abs(cl - 0.5580) > tol:
        raise RuntimeError(f"preflight: CL={cl:.4f}, expected 0.5580 +/- {tol}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="Reference-path checks for the XFOIL driver.")
    ap.add_argument("--preflight", action="store_true",
                    help="run the batch gate and exit 0/1")
    ap.add_argument("--panel-scan", action="store_true",
                    help="CL(5 deg) at several N; confirms PPAR/PANE is live")
    ap.add_argument("--n-panels", type=int, default=N_PANELS_DEFAULT)
    ap.add_argument("--xfoil-bin", default=None)
    args = ap.parse_args()
    xfoil_bin = resolve_xfoil_bin(args.xfoil_bin)

    if args.preflight:
        try:
            preflight(xfoil_bin, n_panels=args.n_panels)
        except RuntimeError as e:
            print(f"PREFLIGHT FAIL  N={args.n_panels}  {e}")
            raise SystemExit(1) from None
        print(f"preflight OK  N={args.n_panels}  {xfoil_bin}")
        raise SystemExit(0)

    if args.panel_scan:
        # If CL does not move with N, PPAR/PANE is a no-op on this path and
        # preflight --n-panels gates nothing.
        for n in (None, 60, 160, 320):
            rows, _ = run_polar_naca("0012", 1e6, [4.0, 5.0],
                                     xfoil_bin=xfoil_bin, n_panels=n,
                                     retry=False)
            r5 = next(r for r in rows if abs(r["alpha"] - 5.0) < 1e-9)
            print(f"  N={str(n):>4}  CL={r5['cl']:.4f}")
        raise SystemExit(0)

    # Default: full smoke test. Straddles zero, so it exercises the partition,
    # the INIT between sweeps, and the blank lines in one shot.
    alphas = np.arange(-5.0, 15.0 + 0.25, 0.5)
    rows, meta = run_polar_naca("0012", 1e6, alphas, xfoil_bin=xfoil_bin,
                                n_panels=args.n_panels)
    print(f"NACA 0012 N={args.n_panels}: "
          f"{meta['n_converged']}/{meta['n_requested']} converged "
          f"({meta['n_retry_recovered']}/{meta['n_retry_attempted']} recovered "
          f"by retry) in {meta['runtime_s']}s + {meta['retry_runtime_s']}s retry")
    for r in rows:
        if r["alpha"] in (-2.5, -2.0, -1.5, 1.5, 2.0, 2.5):   # known dropouts
            print(f"  a={r['alpha']:6.2f}  CL={r['cl']:8.4f}  "
                  f"{r['converged']}  via={r['converged_via']}")
    

