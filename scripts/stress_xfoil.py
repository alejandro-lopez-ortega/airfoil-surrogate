"""Stress test for XFOIL driver

One script with five parts
I1: Garbage input: a .dat of random text → **EXPECT** all rows `converged=False`,
 no exception, no hang, useful message in meta
**I2.** Past stall: alphas 0 → 25 on a thin section → **EXPECT** converged rows up to 
somewhere in the teens, `converged=False` above, no crash
**I3.** The T/F bug: run `fx76120.dat` **with** and **without** name sanitization → 
**EXPECT** materially different CL. If they're identical, 
your build's name detection isn't affected — note that, 
it's a real finding either way.
**I4.** Force a hang: send a keystroke string with `QUIT` omitted →
 **EXPECT** `run_polar` returns after `timeout_s`, flagged as timeout.
 **I5.** Loop three cases, then check `ls /tmp | wc -l` before and after → 
 **EXPECT** unchanged; no leaked temp directories.
"""
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from airfoil_surrogate.xfoil import AF_FILENAME, run_polar, run_polar_from_dat, run_polar_naca


def i1_garbage_input(xfoil_bin):
    """Nonsense .dat -> all rows unconverged, no exception, no hang."""
    alphas = np.arange(0.0, 6.5, 1.0)
    with tempfile.TemporaryDirectory() as d:
        bad = Path(d) / "garbage.dat"
        bad.write_text("this is not an airfoil\nnor is this\n1 2 3 4 5\n")
        rows, meta = run_polar_from_dat(bad, 1e6, alphas, xfoil_bin=xfoil_bin, timeout_s=20)
    ok = meta["n_converged"] == 0 and not meta["timed_out"]
    print(f"I1 garbage input, converged={meta['n_converged']}/{meta['n_requested']} "
        f"timed_out={meta['timed_out']}  {'PASS' if ok else 'FAIL'}")
    return ok

def i2_past_stall(xfoil_bin):
    """Past stall: alphas 0 → 25 on a thin section -> converged rows up to somewhere in the teens."""
    alphas = np.arange(0.0, 25.1, 1.0)
    rows, meta = run_polar_naca("0012", 1e6, alphas, xfoil_bin=xfoil_bin, timeout_s=20)
    n = meta["n_converged"]
    ok = (10 <= n < len(alphas)) and not meta["timed_out"]
    for c in rows:
        print(f"   a={c['alpha']:5.1f}  CL_clean={c['cl']:8.4f}  convrg={c["converged"]}")
    print(f"I2 past stall, converged={meta['n_converged']}/{meta['n_requested']} "
        f"timed_out={meta['timed_out']}  {'PASS' if ok else 'FAIL'}")
    return ok

def run_polar_from_dat_no_sanitize(dat_path: str | Path, re: float, alphas, **kwargs):
    """Sweep an airfoil read from a .dat file."""
    dat_path = Path(dat_path).resolve()

    def prepare(cwd: Path) -> dict[str, Any]:
        import shutil
        target = cwd / AF_FILENAME
        shutil.copyfile(dat_path, target)
        # Return mock metadata so callers expecting the dict keys don't break
        return {
            "dat_path": str(dat_path), 
            "source": dat_path.name,
            "name_sanitized": False,
            "comments_stripped": 0,
        }

    # PANE re-panels onto XFOIL's standard ~160-point distribution. Without it
    # the analysis partly encodes each file's digitisation quality rather than
    # its shape -- UIUC point counts run from ~30 to ~660.
    return run_polar(
        geometry=f"LOAD {AF_FILENAME}\nPANE",
        re=re, alphas=alphas, prepare=prepare, **kwargs
    )

def i3_tf_name_bug(xfoil_bin):
    """FX file with and without name sanitization -> do the results differ?"""
    dat = Path("data/raw/uiuc/fx76120.dat")
    if not dat.exists():
        print("I3 T/F name bug       SKIP (file not found)")
        return True
    alphas = np.arange(0.0, 6.5, 1.0)
    clean, m_clean = run_polar_from_dat(dat, 1e6, alphas, xfoil_bin=xfoil_bin, timeout_s=20)
    raw, m_raw   = run_polar_from_dat_no_sanitize(dat, 1e6, alphas, xfoil_bin=xfoil_bin, timeout_s=20)
    print(f"I3 T/F name bug sanitized: {m_clean['n_converged']}/{m_clean['n_requested']} converged")
    print(f"                raw:       {m_raw['n_converged']}/{m_raw['n_requested']} converged")
    for c, r in zip(clean, raw):
        if c["converged"] or r["converged"]:
            print(f"   a={c['alpha']:5.1f}  CL_clean={c['cl']:8.4f}  CL_raw={r['cl']:8.4f}")
    return True


def i4_hang(xfoil_bin):
    """Timeout fires, kills the process group, leaves no orphan, no temp dir.

    Drives run_polar's REAL kill path via _debug_hang, which makes _invoke
    withhold stdin so XFOIL sits at its first prompt -- the same hang mode a
    missing blank line in the keystroke template produces. The previous
    version built its own Popen/killpg and so verified a copy of the logic
    rather than the logic itself.
    """
    import glob
    import subprocess
    import time

    before = set(glob.glob("/tmp/tmp*"))
    t0 = time.perf_counter()
    rows, meta = run_polar_naca("0012", 1e6, [5.0], xfoil_bin=xfoil_bin,
                                timeout_s=2.0, retry=False, _debug_hang=True)
    el = time.perf_counter() - t0
    time.sleep(0.5)
    orphans = subprocess.run(["pgrep", "-x", "xfoil"],
                             capture_output=True, text=True).stdout.strip()
    leaked = set(glob.glob("/tmp/tmp*")) - before

    ok = (meta["timed_out"]
          and 2.0 <= el < 4.0
          and len(rows) == 1
          and not rows[0]["converged"]
          and not orphans
          and not leaked)
    print(f"I4 hang + orphan      timed_out={meta['timed_out']} wall={el:.2f}s "
          f"rows={len(rows)} orphans={orphans or 'none'} leaked={len(leaked)}  "
          f"{'PASS' if ok else 'FAIL'}")
    return ok

def i5_no_temp_leak(xfoil_bin):
    """Three runs -> no temp directories left behind."""
    import glob
    before = set(glob.glob("/tmp/tmp*")) #glob.glob Returns a list of matching path names.
    alphas = np.arange(0.0, 4.1, 1.0)
    for _ in range(3):
        run_polar_naca("0012", 1e6, alphas, xfoil_bin=xfoil_bin, timeout_s=20)
    after = set(glob.glob("/tmp/tmp*"))
    leaked = after - before
    ok = not leaked
    print(f"I5 temp dir leak      leaked={len(leaked)}  {'PASS' if ok else 'FAIL'}")
    return ok

if __name__ == "__main__":
    import sys
    xfoil_bin = sys.argv[1] if len(sys.argv) > 1 else "xfoil"
    results = [f(xfoil_bin) for f in (i1_garbage_input, i2_past_stall, i3_tf_name_bug, i4_hang, i5_no_temp_leak)]
    print(f"\n{sum(results)}/{len(results)} passed")