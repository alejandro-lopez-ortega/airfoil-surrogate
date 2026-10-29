"""Coordinates -> CST-18, on shapes whose answer is known without any data."""

from __future__ import annotations

import numpy as np
import pytest

from airfoil_surrogate.geometry import fit_cst18, fit_residual, load_coordinates, surface_split


def naca0012(n: int = 101) -> np.ndarray:
    """The analytic NACA 0012, cosine-spaced, Selig order: TE -> upper -> LE -> lower -> TE.
    Open trailing edge (the -0.1015 coefficient), 2n-1 points."""
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    yt = 0.6 * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1015 * x**4)
    upper = np.column_stack([x, yt])[::-1]
    lower = np.column_stack([x, -yt])[1:]
    return np.vstack([upper, lower])


def surface_weights(row: dict) -> np.ndarray:
    return np.array([row[f"u{i}"] for i in range(8)] + [row[f"l{i}"] for i in range(8)])


def rotate(coords: np.ndarray, deg: float) -> np.ndarray:
    """Counterclockwise about the origin (the leading edge): +deg lifts the trailing edge."""
    t = np.radians(deg)
    return coords @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]).T


def test_naca0012_fit_is_symmetric_and_close():
    row, params = fit_cst18(naca0012(), "naca0012")
    w = surface_weights(row)
    assert np.abs(w[:8] + w[8:]).max() < 1e-9            # symmetric section: lower = -upper
    assert abs(row["le_weight"]) < 1e-9
    assert row["norm_rotation_deg"] == pytest.approx(0.0, abs=1e-9)
    assert row["fit_max_dy"] < 1e-3                       # n0012.dat: 1.2e-4
    assert row["te_thickness"] == pytest.approx(0.00252, abs=1e-4)   # 4-digit formula at x=1, both sides
    assert row["airfoil"] == "naca0012.dat"
    assert set(params) >= {"upper_weights", "lower_weights", "leading_edge_weight", "TE_thickness"}


@pytest.mark.parametrize("deg", [2.0, -3.5])
def test_rotation_is_reported_and_removed(deg):
    """The same section, pitched: the 18 numbers don't change; norm_rotation_deg says
    how far. Sign: a trailing edge lifted by +deg (nose down) reads -deg, so a positive
    value means the file's section is pitched nose-up (stcyr234: +3.67)."""
    base, _ = fit_cst18(naca0012())
    row, _ = fit_cst18(rotate(naca0012(), deg))
    assert row["norm_rotation_deg"] == pytest.approx(-deg, abs=1e-6)
    np.testing.assert_allclose(surface_weights(row), surface_weights(base), rtol=0, atol=1e-9)


def test_scale_and_shift_are_removed():
    base, _ = fit_cst18(naca0012())
    row, _ = fit_cst18(2 * naca0012() + np.array([0.3, 0.1]))
    assert row["norm_scale"] == pytest.approx(0.5)
    np.testing.assert_allclose(surface_weights(row), surface_weights(base), rtol=0, atol=1e-9)


def test_surface_split_on_a_diamond():
    diamond = np.array([[1.0, 0.0], [0.5, 0.1], [0.0, 0.0], [0.5, -0.1], [1.0, 0.0]])
    upper, lower = surface_split(diamond)
    np.testing.assert_array_equal(upper, [[0.0, 0.0], [0.5, 0.1], [1.0, 0.0]])
    np.testing.assert_array_equal(lower, [[0.0, 0.0], [0.5, -0.1], [1.0, 0.0]])


def test_fit_residual_of_a_shape_against_itself_is_zero():
    c = naca0012()
    assert fit_residual(c, c) == (0.0, 0.0)


def write_dat(path, lines):
    path.write_text("\n".join(lines) + "\n")
    return path


def test_load_coordinates_with_a_name_line(tmp_path):
    c = naca0012(21)
    f = write_dat(tmp_path / "af.dat", ["NACA 0012 test"] + [f"{x:.6f} {y:.6f}" for x, y in c])
    xy = load_coordinates(f)
    assert xy.shape == c.shape
    np.testing.assert_allclose(xy, c, atol=1e-6)
    assert load_coordinates(str(f)).shape == c.shape        # a str path, as the API will pass


def test_load_coordinates_drops_a_lednicer_count_line(tmp_path):
    c = naca0012(21)
    f = write_dat(tmp_path / "af.dat", ["21. 21."] + [f"{x:.6f} {y:.6f}" for x, y in c])
    xy = load_coordinates(f)
    assert xy.shape == c.shape                               # the count line is not a point
    assert xy[:, 0].max() <= 1.0


def test_load_coordinates_refuses_a_file_with_almost_no_points(tmp_path):
    f = write_dat(tmp_path / "tiny.dat", ["tiny", "1 0", "0 0", "1 0"])
    with pytest.raises(ValueError, match="tiny.dat"):
        load_coordinates(str(f))                             # a str path, so the message can't assume Path
