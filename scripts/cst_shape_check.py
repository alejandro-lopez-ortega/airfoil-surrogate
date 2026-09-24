"""
What shape did the model actually see?

Session D follow-up, M3 week 2. Every CST fit, reconstructed on a dense grid.

WHY
---
b707b's fit_max_dy is 0.0011, yet reconstructed from its own coefficients it is
not an airfoil: ordinary to ~60% chord, then both surfaces rear up to y = 1.05
at 93% chord (max t/c 0.74). fit_residual in fit_cst.py measures the residual
ONLY at the file's own points, so wherever a file has no points the fit is free
to invent anything and the residual cannot see it. The model was given that
invented shape as features, while XFOIL computed the labels from the raw file.

TWO MODES
---------
    uv run scripts/cst_shape_check.py                # census, every airfoil in the CSV
    uv run scripts/cst_shape_check.py b707b b707c    # overlay raw points on the fit

Census writes data/processed/cst_shape_check_v1.csv -- MEASUREMENTS for every
airfoil, no threshold baked in (week 1's te_gap lesson: record everything, pick
the cut with the distribution in view). Per airfoil:

    t_max, x_t_max        max (y_upper - y_lower) and where
    y_up_max, y_lo_min    the surfaces' extremes -- a real section stays well
                          inside +-0.3 chord
    t_min_interior        min thickness between 2% and 98% chord; NEGATIVE means
                          the surfaces cross, which no airfoil does
    ext_up, ext_lo        interior extrema per surface: 1 for an ordinary
                          section, 2 for S-shaped/reflexed lower surfaces
    max_abs_w             largest surface weight, for comparison with Tuesday

Overlay draws the raw file's points (normalised exactly as fit_cst.fit_one does)
over the dense reconstruction, and reports the largest gap between consecutive
file points on each surface -- the place a fit can go wrong unseen. Figures to
results/figs/cst_overlay_<name>.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from aerosandbox.geometry.airfoil.airfoil_families import get_kulfan_coordinates

GEOMETRY = Path("data/processed/geometry_cst18_v1.csv")
OUT = Path("data/processed/cst_shape_check_v1.csv")
FIGS = Path("results/figs")

UP = [f"u{i}" for i in range(8)]
LO = [f"l{i}" for i in range(8)]
N_DENSE = 1000
XG = np.linspace(0.0, 1.0, 2001)


def split(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Selig-ordered coordinates -> (upper, lower), each sorted by x from the LE."""
    le = int(np.argmin(c[:, 0]))
    up, lo = c[: le + 1], c[le:]
    return up[np.argsort(up[:, 0])], lo[np.argsort(lo[:, 0])]


def reconstruct(row: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    c = get_kulfan_coordinates(
        upper_weights=row[UP].to_numpy(float), lower_weights=row[LO].to_numpy(float),
        leading_edge_weight=float(row["le_weight"]), TE_thickness=float(row["te_thickness"]),
        n_points_per_side=N_DENSE, N1=0.5, N2=1.0,
    )
    return split(c)


def n_extrema(y: np.ndarray) -> int:
    d = np.diff(y)
    s = np.sign(d[np.abs(d) > 1e-10])
    return int((np.diff(s) != 0).sum())


def measure(row: pd.Series) -> dict:
    up, lo = reconstruct(row)
    yu, yl = np.interp(XG, up[:, 0], up[:, 1]), np.interp(XG, lo[:, 0], lo[:, 1])
    t = yu - yl
    inner = (XG > 0.02) & (XG < 0.98)
    return {
        "airfoil": row["airfoil"],
        "t_max": t.max(), "x_t_max": XG[np.argmax(t)],
        "y_up_max": up[:, 1].max(), "y_lo_min": lo[:, 1].min(),
        "t_min_interior": t[inner].min(),
        "ext_up": n_extrema(up[:, 1]), "ext_lo": n_extrema(lo[:, 1]),
        "max_abs_w": row[UP + LO].abs().max(),
        "fit_max_dy": row.get("fit_max_dy", np.nan),
    }


def census() -> None:
    g = pd.read_csv(GEOMETRY)
    m = pd.DataFrame([measure(r) for _, r in g.iterrows()])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(OUT, index=False)
    pd.set_option("display.width", 200)
    fmt = lambda x: f"{x:.4g}"                                     # noqa: E731
    print(f"{len(m)} airfoils -> {OUT}\n")
    print("distributions (n0012: t_max 0.120, extrema 1/1)")
    print(m[["t_max", "y_up_max", "y_lo_min", "t_min_interior"]]
          .quantile([0.5, 0.9, 0.99, 0.999, 1.0]).to_string(float_format=fmt), "\n")
    print("interior extrema, upper x lower (rows: upper, cols: lower)")
    print(pd.crosstab(m["ext_up"].clip(upper=6), m["ext_lo"].clip(upper=6)).to_string(), "\n")
    cols = ["t_max", "x_t_max", "y_up_max", "y_lo_min", "t_min_interior",
            "ext_up", "ext_lo", "max_abs_w", "fit_max_dy"]
    print("15 thickest reconstructions:")
    print(m.nlargest(15, "t_max").set_index("airfoil")[cols].to_string(float_format=fmt), "\n")
    crossed = m[m["t_min_interior"] < 0]
    print(f"{len(crossed)} with surfaces crossing between 2% and 98% chord:")
    if len(crossed):
        print(crossed.nsmallest(15, "t_min_interior").set_index("airfoil")[cols]
              .to_string(float_format=fmt))


def overlay(names: list[str]) -> None:
    import aerosandbox as asb
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from fit_cst import RAW_DIR, load_coordinates           # the pipeline's own loader

    g = pd.read_csv(GEOMETRY).set_index("airfoil")
    FIGS.mkdir(parents=True, exist_ok=True)
    for name in names:
        stem = name.removesuffix(".dat")
        row = g.loc[f"{stem}.dat"].copy()
        row["airfoil"] = f"{stem}.dat"
        # normalise exactly as fit_cst.fit_one did
        norm = asb.Airfoil(name=stem, coordinates=load_coordinates(RAW_DIR / f"{stem}.dat")) \
                  .normalize(return_dict=True)
        raw = norm["airfoil"].coordinates.copy()
        raw[:, 0] = np.clip(raw[:, 0], 0.0, 1.0)
        rup, rlo = split(raw)
        cup, clo = reconstruct(row)

        info = [f"{stem}: {len(raw)} file points"]
        for side, r, c in (("upper", rup, cup), ("lower", rlo, clo)):
            gaps = np.diff(r[:, 0])
            k = int(np.argmax(gaps))
            at_pts = np.abs(r[:, 1] - np.interp(r[:, 0], c[:, 0], c[:, 1])).max()
            inside = (c[:, 0] >= r[0, 0]) & (c[:, 0] <= r[-1, 0])
            dense = np.abs(c[inside, 1] - np.interp(c[inside, 0], r[:, 0], r[:, 1])).max()
            info.append(f"  {side}: {len(r)} pts, x {r[0, 0]:.3f}-{r[-1, 0]:.3f}; largest gap "
                        f"{gaps[k]:.3f} (x {r[k, 0]:.3f}-{r[k + 1, 0]:.3f}); |fit - file| "
                        f"at file points {at_pts:.4f}, between them {dense:.4f}")
        te_gap = abs(raw[0, 1] - raw[-1, 1])
        info.append(f"  TE gap in file {te_gap:.4f}   fitted te_thickness {row['te_thickness']:.4f}")
        print("\n".join(info) + "\n")

        fig, axes = plt.subplots(2, 1, figsize=(10, 6.5))
        for ax, xlim in zip(axes, [(-0.02, 1.02), (0.55, 1.01)]):
            ax.plot(cup[:, 0], cup[:, 1], lw=1, c="C0", label="CST fit (dense)")
            ax.plot(clo[:, 0], clo[:, 1], lw=1, c="C0")
            ax.plot(raw[:, 0], raw[:, 1], ".", ms=3, c="C3", label="file points")
            ax.set_xlim(*xlim)
            ax.axhline(0, c="k", lw=0.4)
        axes[0].set_aspect("equal")
        axes[0].set_title(f"{stem}: file points over the fit the model saw", fontsize=9)
        axes[1].set_title("aft 45% of chord, y auto-scaled", fontsize=9)
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        out = FIGS / f"cst_overlay_{stem}.png"
        fig.savefig(out, dpi=120)
        plt.close(fig)
        print(f"  -> {out}\n")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        overlay(sys.argv[1:])
    else:
        census()