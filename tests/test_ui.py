"""The page: a polar from an uploaded file, drawn, with the same refusals as the API.

Data-free. Same tiny two-member model as test_api.py (one hidden layer of 8,
never trained: the numbers mean nothing, the plumbing is what is tested). The
page's functions are called directly; the last tests start the whole app
in-process with TestClient, page attached, and check the API still answers.
"""

from __future__ import annotations

import subprocess
import sys

import gradio as gr
import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from airfoil_surrogate import corpus, ui
from airfoil_surrogate.bundle import Standardizer, build_mlp, save_bundle
from airfoil_surrogate.features import ALPHA_RANGE, DEFAULT_ALPHAS, FEATURES, TARGETS
from airfoil_surrogate.geometry import fit_cst18, load_coordinates
from airfoil_surrogate.surrogate import Surrogate


def naca0012(n: int = 101) -> np.ndarray:
    """The analytic section, open TE, cosine-spaced, Selig order (as in test_api.py)."""
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    yt = 5 * 0.12 * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2
                     + 0.2843 * x**3 - 0.1015 * x**4)
    return np.vstack([np.column_stack([x[::-1], yt[::-1]]), np.column_stack([x[1:], -yt[1:]])])


def write_dat(path, coords, name="TEST SECTION"):
    path.write_text(name + "\n" + "\n".join(f"{x:.6f} {y:.6f}" for x, y in coords) + "\n")
    return str(path)


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    """fold0.pt and fold1.pt, as in test_api.py."""
    rng = np.random.default_rng(0)
    n = 64
    train = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    train["log10_re"] = rng.uniform(5, 7, n)
    train["alpha"] = rng.uniform(*ALPHA_RANGE, n)
    for t, (lo, hi) in zip(TARGETS, [(-0.5, 1.5), (-2.5, -1.0), (-0.2, 0.05)]):
        train[t] = rng.uniform(lo, hi, n)
    d = tmp_path_factory.mktemp("tiny_model")
    for k in range(2):
        torch.manual_seed(k)
        save_bundle(d / f"fold{k}.pt", build_mlp([8]), Standardizer().fit(train),
                    {"hidden": [8]}, train, data_version="test", commit="0000000")
    return d


@pytest.fixture(scope="module")
def surrogate(model_dir):
    return Surrogate.load(model_dir)


@pytest.fixture
def n0012_file(tmp_path):
    return write_dat(tmp_path / "n0012_test.dat", naca0012())


# --- the computation -----------------------------------------------------------

def test_a_file_gives_a_polar_on_the_training_grid(n0012_file, surrogate):
    polar, diag, closest, name, re, *_ = ui.run_polar(n0012_file, 6.0, surrogate)
    assert name == "n0012_test" and re == 1e6
    assert polar["alpha"].tolist() == list(DEFAULT_ALPHAS)
    assert diag["n_members"] == 2 and abs(diag["norm_rotation_deg"]) < 1e-6
    assert closest is None             # the tiny model's data version, "test", has no shapes file


def test_the_slider_ends_are_the_re_range_exactly(n0012_file, surrogate):
    assert ui.run_polar(n0012_file, 5.0, surrogate).re == 1e5
    assert ui.run_polar(n0012_file, 7.0, surrogate).re == 1e7


@pytest.mark.filterwarnings("ignore::RuntimeWarning")   # aerosandbox divides by the zero chord, on purpose
@pytest.mark.parametrize("content", [
    "",                                          # empty file
    "JUST A NAME\n",                             # no coordinates
    "POINT\n" + "0.0 0.0\n" * 10,                # ten copies of one point: no chord
])
def test_bad_files_are_a_message_not_a_crash(tmp_path, surrogate, content):
    path = tmp_path / "bad.dat"
    path.write_text(content)
    with pytest.raises(gr.Error):
        ui.run_polar(str(path), 6.0, surrogate)


def test_no_file_is_a_message(surrogate):
    with pytest.raises(gr.Error, match="Upload"):
        ui.run_polar(None, 6.0, surrogate)


# --- what the page shows -------------------------------------------------------

def test_the_figure_has_four_panels_three_bands_and_the_flags(n0012_file, surrogate):
    polar, _, _, name, re, *_ = ui.run_polar(n0012_file, 6.0, surrogate)
    polar.loc[[2, 5, 30], "out_of_range"] = True
    fig = ui.polar_figure(polar, name, re)
    axes = fig.get_axes()
    assert len(axes) == 4
    assert sum(len(ax.collections) for ax in axes) == 3           # a band on cl, cd, cm; none on cl-cd
    for ax in axes:                                               # three hollow markers on every panel
        hollow = [ln for ln in ax.get_lines() if ln.get_markerfacecolor() == "none"]
        assert len(hollow) == 1 and len(hollow[0].get_xdata()) == 3
    assert axes[1].get_yscale() == "log"


def test_no_flags_means_no_hollow_markers(n0012_file, surrogate):
    polar, _, _, name, re, *_ = ui.run_polar(n0012_file, 6.0, surrogate)
    polar["out_of_range"] = False
    fig = ui.polar_figure(polar, name, re)
    assert not any(ln.get_markerfacecolor() == "none" for ax in fig.get_axes() for ln in ax.get_lines())


def test_the_band_is_the_spread_times_its_calibrated_factor(n0012_file, surrogate):
    """The band is BAND_FACTOR times the spread, per coefficient, as in the write-up's
    Table 7; the drag band is taken in log10(cd), where the networks predict it."""
    k = ui.BAND_FACTOR
    assert k == {"cl": 1.36, "log10_cd": 1.63, "cm": 1.51}
    polar, _, _, name, re, *_ = ui.run_polar(n0012_file, 6.0, surrogate)
    ax_cl, ax_cd, ax_cm, _ = ui.polar_figure(polar, name, re).get_axes()
    cases = [
        (ax_cl, "cl", lambda v: v),
        (ax_cd, "log10_cd", lambda v: 10.0**v),          # the axis shows cd itself
        (ax_cm, "cm", lambda v: v),
    ]
    for ax, col, on_axis in cases:
        mid, s = polar[col], polar[f"{col}_spread"]
        y = ax.collections[0].get_paths()[0].vertices[:, 1]
        assert y.min() == pytest.approx(on_axis(mid - k[col] * s).min(), rel=1e-5, abs=1e-7)
        assert y.max() == pytest.approx(on_axis(mid + k[col] * s).max(), rel=1e-5, abs=1e-7)


def test_the_contour_is_the_file_and_its_fit(n0012_file, surrogate):
    """The file's points, normalised to a unit chord, and the CST reconstruction: on
    the analytic NACA 0012 they agree to the fit's own error. One line per element,
    none for the closest airfoil when there is no shapes file."""
    r = ui.run_polar(n0012_file, 6.0, surrogate)
    assert r.points[:, 0].min() == pytest.approx(0, abs=1e-9)
    assert r.points[:, 0].max() == pytest.approx(1, abs=1e-6)
    assert r.fit[:, 1].max() == pytest.approx(r.points[:, 1].max(), abs=1e-3)   # 12 % thick: 0.06
    ax = ui.contour_figure(r, "test").get_axes()[0]
    assert len(ax.get_lines()) == 2 and ax.get_aspect() == 1.0


def test_the_csv_is_the_polar(n0012_file, surrogate):
    polar, _, _, name, re, *_ = ui.run_polar(n0012_file, 5.5, surrogate)
    path = ui.write_csv(polar, name, re)
    assert path.endswith("n0012_test_Re3.16e5.csv")
    back = pd.read_csv(path)
    assert list(back.columns) == list(polar.columns) and len(back) == 41


def test_the_diagnostics_table_names_every_check(n0012_file, surrogate):
    polar, diag, closest, *_ = ui.run_polar(n0012_file, 6.0, surrogate)
    md = ui.diagnostics_markdown(polar, diag, closest)
    for words in ("Closest training airfoil", "Rotation", "CST fit", "Largest CST weight",
                  "pinned", "outside the training range", "2 networks"):
        assert words in md


def test_re_text():
    assert ui.re_text(1e6) == "1e6" and ui.re_text(1e5) == "1e5" and ui.re_text(10**5.5) == "3.16e5"


def test_the_examples_ship_with_the_package_and_load():
    for path in ui.EXAMPLES:
        assert path.exists(), f"{path} missing"
        assert len(load_coordinates(path)) >= 20


# --- the closest training airfoil ----------------------------------------------

def test_shapes_are_rebuilt_exactly_as_aerosandbox_does():
    """corpus.surfaces is a vectorised copy of get_kulfan_coordinates, leading-edge
    term and trailing-edge thickness included: on the same grid they must agree."""
    from aerosandbox.geometry.airfoil.airfoil_families import get_kulfan_coordinates
    path = ui.EXAMPLES[2]                                          # e423: a large leading-edge term
    row, params = fit_cst18(load_coordinates(path), path.stem)
    ref = get_kulfan_coordinates(**params, n_points_per_side=len(corpus.X))
    n = len(corpus.X)
    mine = corpus.surfaces([row[c] for c in corpus.PARAMS])[0]
    np.testing.assert_allclose(ref[:n, 1][::-1], mine[:n], atol=1e-12)   # upper, LE -> TE
    np.testing.assert_allclose(ref[n - 1:, 1], mine[n:], atol=1e-12)     # lower, LE -> TE


def test_distance_is_zero_to_itself_and_grows_with_thickness():
    row, _ = fit_cst18(naca0012(), "a")
    thicker, _ = fit_cst18(naca0012() * [1.0, 1.1], "b")         # 12 % -> 13.2 % thick
    s = corpus.surfaces([[row[c] for c in corpus.PARAMS], [thicker[c] for c in corpus.PARAMS]],
                        te=False)
    assert np.abs(s[0] - s[0]).max() == 0
    gap = np.abs(s[0] - s[1]).max()
    assert 0.003 < gap < 0.01          # about 10 % of the half-thickness, ~0.006 chord


def test_distance_ignores_the_trailing_edge_but_not_the_nose():
    row, _ = fit_cst18(naca0012(), "a")
    p = np.array([row[c] for c in corpus.PARAMS])
    other_te, other_nose = p.copy(), p.copy()
    other_te[17] += 0.01                                          # a 1 % chord TE gap
    other_nose[16] += 0.1                                         # a leading-edge term
    s = corpus.surfaces([p, other_te, other_nose], te=False)
    assert np.abs(s[0] - s[1]).max() == 0
    assert np.abs(s[0] - s[2]).max() > corpus.SAME_SECTION


def test_every_shipped_shapes_file_finds_its_own_airfoils():
    files = sorted(corpus.DATA_DIR.glob("corpus_shapes_*.csv"))
    if not files:
        pytest.skip("no shapes file yet: run scripts/export_corpus_shapes.py")
    for path in files:
        version = path.stem.removeprefix("corpus_shapes_")
        df = pd.read_csv(path)
        for row in df.sample(min(20, len(df)), random_state=0).to_dict("records"):
            name, d = corpus.nearest(row, version)
            assert d < 1e-8


def test_describe_uses_the_leak_check_and_calibration_thresholds():
    assert "in the training set" in corpus.describe(("x", 0.001))
    assert "close relative" in corpus.describe(("x", 0.004))
    assert corpus.describe(("x", 0.008)) == "x, 0.80 % chord away"
    far, very_far = corpus.describe(("x", 0.015)), corpus.describe(("x", 0.03))
    assert "⚠" in far and "⚠⚠" not in far and "1.6 times" in far
    assert "⚠⚠" in very_far and "4 times" in very_far
    assert "not available" in corpus.describe(None)


# --- the whole app -------------------------------------------------------------

def test_the_page_and_the_api_share_one_app(model_dir):
    """The API's start-up still runs with the page attached (the model loads), and
    /health, /polar and /docs answer as before; "/" is the page."""
    with TestClient(ui.create_ui_app(model_dir)) as c:
        h = c.get("/health")
        assert h.status_code == 200 and h.json()["n_members"] == 2
        r = c.post("/polar", json={"coordinates": naca0012().tolist(), "re": 1e6})
        assert r.status_code == 200 and len(r.json()["polar"]) == 41
        assert c.get("/docs").status_code == 200
        page = c.get("/")
        assert page.status_code == 200 and "text/html" in page.headers["content-type"]


def test_the_api_alone_does_not_import_gradio():
    """api.py stays a page-free module: uvicorn airfoil_surrogate.api:app still
    serves only the API."""
    out = subprocess.run([sys.executable, "-c",
                          "import sys, airfoil_surrogate.api; print('gradio' in sys.modules)"],
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
