"""
Does a running server give the package's polars, and how long does one call take?

    uv run scripts/check_api.py                                  # http://localhost:8000, 25 airfoils, Re 1e6
    uv run scripts/check_api.py --url http://localhost:8000 --n 50 --re 3e5

M5 week 2. check_serving.py asks whether the package reproduces M3; this asks
whether a SERVER reproduces the package: the same coordinates through POST /polar
and through predict_polar in this process, both on the CPU. The server can be
uvicorn on the host or the container; the script doesn't care.

Bar: --tol, 1e-5, the CPU tolerance. Expected 0 when the server runs the same
torch build as this process; a few e-7 if its CPU wheel sums in another order.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

from airfoil_surrogate.geometry import load_coordinates
from airfoil_surrogate.surrogate import Surrogate, predict_polar

RAW_DIR = Path("data/raw/uiuc")
MANIFEST = Path("configs/airfoils_m2_v2.txt")      # bare stems, `#` header
COLS = ["alpha", "cl", "cd", "cm", "log10_cd", "cl_spread", "log10_cd_spread", "cm_spread"]


def get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.loads(r.read())


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model-dir", default="models/mlp_tuned_v2")
    ap.add_argument("--n", type=int, default=25, help="airfoils, spaced through the manifest")
    ap.add_argument("--re", type=float, default=1e6)
    ap.add_argument("--tol", type=float, default=1e-5)
    args = ap.parse_args()

    names = [ln.strip().removesuffix(".dat") for ln in MANIFEST.read_text().splitlines()
             if ln.strip() and not ln.startswith("#")]
    names = names[:: max(1, len(names) // args.n)][: args.n]

    s = Surrogate.load(args.model_dir, device="cpu")
    health = get(f"{args.url}/health")
    print(f"{args.url}/health: {health}")
    assert health["n_members"] == s.n_members and health["commit"] == s.commit, \
        "the server's model is not this folder's model"

    alphas = np.arange(-5.0, 15.01, 0.5)
    worst = {c: 0.0 for c in COLS}
    ms = []
    for name in names:
        coords = load_coordinates(RAW_DIR / f"{name}.dat")
        body = {"coordinates": coords.tolist(), "re": args.re, "alphas": alphas.tolist(), "name": name}
        t0 = time.perf_counter()
        out = post(f"{args.url}/polar", body)
        ms.append(1e3 * (time.perf_counter() - t0))
        local, diag = predict_polar(s, coords, args.re, alphas, name=name)
        rows = out["polar"]
        for c in COLS:
            d = float(np.abs(np.array([r[c] for r in rows]) - local[c].to_numpy()).max())
            worst[c] = max(worst[c], d)
        assert out["diagnostics"]["commit"] == diag["commit"]

    ms = np.array(ms)
    print(f"{len(names)} airfoils at Re {args.re:g}, 41 alphas each: round trip "
          f"median {np.median(ms):.1f} ms, p90 {np.percentile(ms, 90):.1f} ms, "
          f"first {ms[0]:.1f} ms (the warm-up)")
    print("max |server - package|  " + "  ".join(f"{c} {v:.3e}" for c, v in worst.items()))
    w = max(worst.values())
    print(f"worst {w:.3e}  (tol {args.tol:g})")
    if w > args.tol:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
