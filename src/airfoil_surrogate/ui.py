"""The page: upload a .dat file, get a polar, drawn.

    uv run uvicorn airfoil_surrogate.ui:app        # the page at /, the API at /polar, /health, /docs

M5 week 3. create_ui_app() builds the same app as api.create_app() and attaches
a Gradio page to it at "/" (decision 2). Routes defined first are matched first,
so /polar, /health and /docs answer exactly as before; the page takes the rest.

The page calls predict_polar in this process (decision 1): the same function
behind POST /polar, with the same refusals, shown as a red message on the page
instead of a 422.

Since M6, both indicators on the page are read against measured error (write-up
Sec. VII), replacing M5's decision 5, which made no claim about error. The band is
the spread of the five networks times BAND_FACTOR, the multiple that contained
XFOIL's value in about two out of three cases on airfoils the networks had not seen.
The closest training airfoil's distance is flagged beyond 0.01 and 0.02 chord,
where the error was measured to grow (corpus.describe).
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import aerosandbox as asb
import gradio as gr
import numpy as np
import pandas as pd
from aerosandbox.geometry.airfoil.airfoil_families import get_kulfan_coordinates
from fastapi import FastAPI
from matplotlib.figure import Figure

from airfoil_surrogate import corpus
from airfoil_surrogate.api import create_app
from airfoil_surrogate.features import DEFAULT_ALPHAS, RE_RANGE, TARGETS, OutsideTrainingGrid
from airfoil_surrogate.geometry import fit_cst18, load_coordinates
from airfoil_surrogate.surrogate import Surrogate, predict_polar

EXAMPLES_DIR = Path(__file__).parent / "examples"
EXAMPLES = [EXAMPLES_DIR / f"{n}.dat" for n in ("n0012", "clarky", "e423")]

# The multiple of the five networks' spread that contained XFOIL's value in 68 % of
# cases, measured with four nested networks on airfoils none of them had seen
# (M6 calibration, results/m6_calibration_band_v2.md; write-up Table 7).
BAND_FACTOR = {"cl": 1.36, "log10_cd": 1.63, "cm": 1.51}
BAND_LABEL = "contains XFOIL's value in about 2 out of 3 cases"
COLOR = "#1f5fa8"
FLAG_COLOR = "#c0392b"

INTRO = """\
## airfoil-surrogate
A fast stand-in for XFOIL. Upload an airfoil's coordinates (a `.dat` file in Selig order,
as in the UIUC database), pick a Reynolds number, and get the polar the networks predict
XFOIL would compute: α from −5° to 15°, measured from the chord line.

The shaded band is the spread of the five networks, widened so that, on airfoils they had
not seen, it contained XFOIL's value in about two out of three cases (less often where it is
narrowest). Read it as a ranking: a wider band marks a less reliable prediction, and a miss
can be much larger than the band. Hollow red markers are predictions outside the range of values the networks were
trained on. The contour shows your file's points, the 18-number shape fit the networks actually
see, and the closest airfoil they were trained on: if the fit strays from your points, the
polar is for the fit, not for your file. Errors grow with the distance to the closest
training airfoil: in tests, beyond 1 % of chord they were about 1.6 times the typical value,
and beyond 2 %, about 4 times.

This demo sleeps when nobody is using it: the first load after a quiet spell takes about 30 seconds.
"""


# --- the computation: file in, polar out ---------------------------------------

class Result(NamedTuple):
    polar: pd.DataFrame        # predict_polar's table
    diag: dict                 # predict_polar's diagnostics
    closest: tuple | None      # (name, distance as a fraction of chord), or None
    name: str
    re: float
    points: np.ndarray         # the file's points, normalised: chord on the x axis from 0 to 1
    fit: np.ndarray            # the CST-18 reconstruction: the shape the networks see


def run_polar(path: str | None, log10_re: float, surrogate: Surrogate) -> Result:
    """Everything the page shows, for one uploaded file. Every refusal is a
    gr.Error, which the page shows as a message."""
    if path is None:
        raise gr.Error("Upload a .dat file, or click one of the examples.")
    name = Path(path).stem
    try:
        coords = load_coordinates(path)
    except Exception as e:                           # anything unreadable is the file's problem
        raise gr.Error(f"Could not read {Path(path).name} as airfoil coordinates: {e}") from e

    re = float(np.clip(10.0 ** log10_re, *RE_RANGE))   # the slider's ends, exactly
    # The same refusals as the API's /polar, in the same words.
    try:
        polar, diag = predict_polar(surrogate, coords, re, np.asarray(DEFAULT_ALPHAS), name=name)
        # The same fit predict_polar ran, again, for the drawing (a quarter of a ms).
        cst_row, params = fit_cst18(np.asarray(coords, dtype=np.float64), name)
        points = asb.Airfoil(name=name, coordinates=coords).normalize(return_dict=True)
        fit = get_kulfan_coordinates(**params)
    except OutsideTrainingGrid as e:
        raise gr.Error(str(e)) from e
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as e:
        raise gr.Error(f"The coordinates could not be fitted: {e}") from e
    if not np.isfinite(polar[TARGETS].to_numpy()).all():
        raise gr.Error("The fit of these coordinates gives non-finite values: is this a closed "
                       "section in Selig order, with a non-zero chord?")
    closest = corpus.nearest(cst_row, surrogate.data_version)
    return Result(polar, diag, closest, name, re, points["airfoil"].coordinates, fit)


# --- what the page shows -------------------------------------------------------

def contour_figure(r: Result, data_version: str) -> Figure:
    """The section: the file's points, the CST fit, and the closest training airfoil."""
    fig = Figure(figsize=(11, 2.8), layout="constrained")
    ax = fig.subplots()
    if r.closest is not None and (c := corpus.contour(r.closest[0], data_version)) is not None:
        x, yu, yl = c
        ax.plot(np.r_[x[::-1], x[1:]], np.r_[yu[::-1], yl[1:]], "--", color="0.55", lw=1.2,
                label=f"closest training airfoil: {r.closest[0]}")
    ax.plot(r.fit[:, 0], r.fit[:, 1], color=COLOR, lw=1.8, label="CST-18 fit (what the networks see)")
    ax.plot(r.points[:, 0], r.points[:, 1], ".", color="k", ms=3.5, label="points in the file")
    ax.set_aspect("equal")
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("x / c")
    ax.set_ylabel("y / c")
    ax.grid(alpha=0.3)
    fig.legend(loc="outside right upper", fontsize=8, frameon=False)
    return fig


def polar_figure(polar: pd.DataFrame, name: str, re: float) -> Figure:
    """Four panels: cl, cd and cm against alpha, and cl against cd. No pyplot, so
    nothing stays open between requests."""
    fig = Figure(figsize=(11, 8), layout="constrained")
    (ax_cl, ax_cd), (ax_cm, ax_polar) = fig.subplots(2, 2)
    a = polar["alpha"].to_numpy()
    flag = polar["out_of_range"].to_numpy(bool)

    cl, s_cl = polar["cl"].to_numpy(), polar["cl_spread"].to_numpy()
    lcd, s_lcd = polar["log10_cd"].to_numpy(), polar["log10_cd_spread"].to_numpy()
    cm, s_cm = polar["cm"].to_numpy(), polar["cm_spread"].to_numpy()
    cd = 10.0**lcd

    # cd's spread lives in log10(cd), where the networks predict it: the band is
    # 10**(log10_cd +- k * spread), a factor either side rather than a difference.
    k_cl, k_cd, k_cm = BAND_FACTOR["cl"], BAND_FACTOR["log10_cd"], BAND_FACTOR["cm"]
    panels = [
        (ax_cl, cl, cl - k_cl * s_cl, cl + k_cl * s_cl, "$c_l$"),
        (ax_cd, cd, 10.0 ** (lcd - k_cd * s_lcd), 10.0 ** (lcd + k_cd * s_lcd), "$c_d$"),
        (ax_cm, cm, cm - k_cm * s_cm, cm + k_cm * s_cm, "$c_m$"),
    ]
    for ax, y, lo, hi, label in panels:
        ax.fill_between(a, lo, hi, color=COLOR, alpha=0.25, lw=0, label=BAND_LABEL)
        ax.plot(a, y, color=COLOR, lw=1.8, label="mean of the five networks")
        if flag.any():
            ax.plot(a[flag], y[flag], "o", mfc="none", mec=FLAG_COLOR, mew=1.5,
                    label="outside the training range")
        ax.set_xlabel("α (deg, from the chord line)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    ax_cd.set_yscale("log")

    ax_polar.plot(cd, cl, color=COLOR, lw=1.8)
    if flag.any():
        ax_polar.plot(cd[flag], cl[flag], "o", mfc="none", mec=FLAG_COLOR, mew=1.5)
    ax_polar.set_xlabel("$c_d$")
    ax_polar.set_ylabel("$c_l$")
    ax_polar.grid(alpha=0.3)

    # One legend for the figure, under the panels, so it never hides a curve.
    fig.legend(*ax_cl.get_legend_handles_labels(), loc="outside lower center", ncols=3,
               fontsize=9, frameon=False)
    fig.suptitle(f"{name}   Re = {re_text(re)}")
    return fig


def re_text(re: float) -> str:
    """1e6 -> '1e6', 316227.8 -> '3.16e5': for titles and file names."""
    mantissa, exponent = f"{re:.3g}".split("e")
    return f"{mantissa}e{int(exponent)}"


def diagnostics_markdown(polar: pd.DataFrame, diag: dict, closest) -> str:
    """The checks that say how ordinary this shape is, as a small table."""
    warn = " ⚠"
    n_flag = int(polar["out_of_range"].sum())
    rows = [
        ("Closest training airfoil", corpus.describe(closest)),
        ("Rotation of the file's chord line",
         f"{diag['norm_rotation_deg']:+.2f}° (positive: the section is pitched nose-up in the "
         "file; α on the plots is from the chord line)"),
        ("CST fit, largest error", f"{100 * diag['fit_max_dy']:.3f} % chord"),
        ("Largest CST weight",
         f"{diag['max_abs_weight']:.2f}" + (warn + " above 2: an unusual or badly digitised "
                                            "shape" if diag["weights_flag"] else "")),
        ("Trailing-edge thickness pinned to zero by the fit",
         "yes" + warn if diag["te_thickness_pinned"] else "no"),
        ("Points outside the training range", f"{n_flag} of {len(polar)}" + (warn if n_flag else "")),
        ("Model", f"{diag['n_members']} networks, data {diag['data_version']}, "
                  f"commit {diag['commit']}"),
    ]
    return "| check | |\n|---|---|\n" + "\n".join(f"| {k} | {v} |" for k, v in rows)


def write_csv(polar: pd.DataFrame, name: str, re: float) -> str:
    """The polar as a CSV file with a readable name; Gradio serves it for download."""
    path = Path(tempfile.mkdtemp(prefix="polar_")) / f"{name}_Re{re_text(re)}.csv"
    polar.to_csv(path, index=False)
    return str(path)


# --- the page ------------------------------------------------------------------

def build_ui(get_surrogate: Callable[[], Surrogate]) -> gr.Blocks:
    """The page. get_surrogate is called at click time: the model is loaded by the
    API's start-up, which hasn't happened yet when the page is built."""

    def compute(path, log10_re):
        s = get_surrogate()
        r = run_polar(path, log10_re, s)
        return (contour_figure(r, s.data_version), polar_figure(r.polar, r.name, r.re),
                diagnostics_markdown(r.polar, r.diag, r.closest), write_csv(r.polar, r.name, r.re))

    # analytics_enabled=False: Gradio otherwise reports usage to its own servers.
    with gr.Blocks(title="airfoil-surrogate", analytics_enabled=False) as page:
        gr.Markdown(INTRO)
        with gr.Row():
            with gr.Column(scale=1):
                dat = gr.File(label="Airfoil coordinates (.dat)", file_types=[".dat", ".txt"],
                              type="filepath")
                gr.Examples(examples=[[str(p)] for p in EXAMPLES], inputs=[dat],
                            label="…or try one of these")
                log10_re = gr.Slider(5.0, 7.0, value=6.0, step=0.01,
                                     label="log₁₀ Re   (5 = 1×10⁵, 6 = 1×10⁶, 7 = 1×10⁷)")
                go = gr.Button("Compute polar", variant="primary")
                diag_md = gr.Markdown()
                csv = gr.File(label="The polar as CSV")
            with gr.Column(scale=2):
                shape = gr.Plot(label="Section")
                plot = gr.Plot(label="Polar")
        go.click(compute, inputs=[dat, log10_re], outputs=[shape, plot, diag_md, csv],
                 api_name="compute")
    return page


def create_ui_app(model_dir: str | os.PathLike | None = None) -> FastAPI:
    """The API app with the page attached at "/". The tests call this with a tiny model."""
    app = create_app(model_dir)
    page = build_ui(lambda: app.state.surrogate)
    return gr.mount_gradio_app(app, page, path="/", allowed_paths=[str(EXAMPLES_DIR)], max_file_size="1mb")


app = create_ui_app()
