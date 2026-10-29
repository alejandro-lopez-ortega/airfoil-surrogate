"""The served model: tiny networks saved as bundles, loaded as one Surrogate.

Nothing here needs data/ or models/: the bundles are built in a temp folder from a
synthetic frame, with the package's own save_bundle, so they have the real format.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from airfoil_surrogate.bundle import Standardizer, build_mlp, predict_bundle, save_bundle
from airfoil_surrogate.features import FEATURES, TARGETS
from airfoil_surrogate.surrogate import Surrogate, features_frame, predict_polar


def naca0012(n: int = 101) -> np.ndarray:
    """The analytic NACA 0012, Selig order (as in test_geometry.py)."""
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    yt = 0.6 * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1015 * x**4)
    return np.vstack([np.column_stack([x, yt])[::-1], np.column_stack([x, -yt])[1:]])


def synthetic(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(0, 0.1, (n, 18)), columns=FEATURES[:18])
    df["log10_re"] = rng.uniform(5, 7, n)
    df["alpha"] = rng.uniform(-5, 15, n)
    df["cl"] = 0.11 * df["alpha"] + df["u0"]
    df["log10_cd"] = -2 + 0.01 * df["alpha"] ** 2 / 10
    df["cm"] = -0.05 + 0.1 * df["l0"]
    return df


def make_bundle(path, seed: int, hidden=(8,), data_version="vtest") -> None:
    train = synthetic(seed=seed)
    torch.manual_seed(seed)
    model = build_mlp(list(hidden))
    save_bundle(path, model, Standardizer().fit(train), {"hidden": list(hidden)}, train,
                data_version=data_version, commit="abc1234")


@pytest.fixture
def two_members(tmp_path):
    for k in (0, 1):
        make_bundle(tmp_path / f"fold{k}.pt", seed=k)
    return tmp_path


def test_load_reports_its_members(two_members):
    s = Surrogate.load(two_members)
    assert s.n_members == 2
    assert s.hidden == [8]
    assert s.data_version == "vtest" and s.commit == "abc1234"
    assert s.device == torch.device("cpu")                  # decision 5: CPU by default


def test_load_refuses_an_empty_folder(tmp_path):
    with pytest.raises(ValueError, match="No fold"):
        Surrogate.load(tmp_path)


def test_load_refuses_a_gap_in_the_folds(tmp_path):
    make_bundle(tmp_path / "fold0.pt", seed=0)
    make_bundle(tmp_path / "fold2.pt", seed=2)
    with pytest.raises(ValueError, match="fold1"):
        Surrogate.load(tmp_path)


def test_load_refuses_members_that_disagree(tmp_path):
    make_bundle(tmp_path / "fold0.pt", seed=0, hidden=(8,))
    make_bundle(tmp_path / "fold1.pt", seed=1, hidden=(4,))
    with pytest.raises(ValueError, match="hidden"):
        Surrogate.load(tmp_path)


def test_predict_is_the_mean_of_the_members(two_members):
    df = synthetic(n=50, seed=9)
    s = Surrogate.load(two_members)
    mean, spread = s.predict(df[FEATURES])
    each = [predict_bundle(two_members / f"fold{k}.pt", df) for k in (0, 1)]
    stack = np.stack([np.column_stack([e[t] for t in TARGETS]) for e in each])
    np.testing.assert_array_equal(mean, stack.mean(axis=0))
    np.testing.assert_array_equal(spread, stack.std(axis=0))
    assert s.predict_members(df[FEATURES]).shape == (2, 50, 3)


def test_one_member_has_zero_spread_and_is_that_member(two_members):
    df = synthetic(n=50, seed=9)
    s = Surrogate.load(two_members)
    mean, spread = s.predict(df[FEATURES], members=[1])
    assert (spread == 0).all()
    only = predict_bundle(two_members / "fold1.pt", df)
    np.testing.assert_array_equal(mean, np.column_stack([only[t] for t in TARGETS]))


def test_features_frame_follows_the_contract():
    row = {c: float(i) for i, c in enumerate(FEATURES[:18])}
    ff = features_frame(row, 3e5, [-5.0, 0.0, 15.0])
    assert list(ff.columns) == FEATURES
    assert len(ff) == 3
    assert (ff["log10_re"] == np.log10(3e5)).all()
    assert ff["alpha"].tolist() == [-5.0, 0.0, 15.0]
    assert (ff["u3"] == 3.0).all() and (ff["te_thickness"] == 17.0).all()


def test_predict_polar_end_to_end(two_members):
    s = Surrogate.load(two_members)
    alphas = np.arange(-5, 15.01, 0.5)
    polar, diag = predict_polar(s, naca0012(), 1e6, alphas, name="naca0012")
    assert len(polar) == 41
    assert set(polar.columns) >= {"alpha", "cl", "cd", "cm", "log10_cd", "cl_spread",
                                  "log10_cd_spread", "cm_spread", "out_of_range"}
    np.testing.assert_array_equal(polar["alpha"], alphas)
    np.testing.assert_allclose(polar["cd"], 10 ** polar["log10_cd"])
    assert np.isfinite(polar[["cl", "cd", "cm"]].to_numpy()).all()
    assert diag["n_members"] == 2 and diag["data_version"] == "vtest"
    assert diag["norm_rotation_deg"] == pytest.approx(0.0, abs=1e-9)
    assert diag["weights_flag"] is False and diag["te_thickness_pinned"] is False
    assert isinstance(diag["max_abs_weight"], float)


@pytest.mark.parametrize("alphas, re, match", [
    ([0.0, 15.5], 1e6, r"alpha \[15\.5\]"),
    ([-5.5, 0.0], 1e6, r"alpha \[-5\.5\]"),
    ([0.0, float("nan")], 1e6, "alpha"),
    ([0.0], 5e4, "Re"),
    ([0.0], 2e7, "Re"),
    ([0.0], float("nan"), "Re"),
])
def test_predict_polar_refuses_outside_the_grid(two_members, alphas, re, match):
    s = Surrogate.load(two_members)
    with pytest.raises(ValueError, match=match):
        predict_polar(s, naca0012(), re, alphas)


def test_out_of_range_follows_the_training_range(two_members):
    s = Surrogate.load(two_members)
    for _, _, b in s.members:                  # every target's range made unreachable
        b["y_min"] = torch.full((3,), 1e9, dtype=torch.float64)
        b["y_max"] = torch.full((3,), 2e9, dtype=torch.float64)
    polar, _ = predict_polar(s, naca0012(), 1e6, [0.0, 5.0])
    assert polar["out_of_range"].all()
    for _, _, b in s.members:                  # and made all-encompassing
        b["y_min"] = torch.full((3,), -1e9, dtype=torch.float64)
        b["y_max"] = torch.full((3,), 1e9, dtype=torch.float64)
    polar, _ = predict_polar(s, naca0012(), 1e6, [0.0, 5.0])
    assert not polar["out_of_range"].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_predict_polar_on_the_gpu(two_members):
    """Bundles loaded to the GPU keep every tensor there, y_min/y_max included (27 Oct)."""
    cpu = Surrogate.load(two_members)
    gpu = Surrogate.load(two_members, device="cuda")
    p_cpu, _ = predict_polar(cpu, naca0012(), 1e6, [0.0, 5.0])
    p_gpu, _ = predict_polar(gpu, naca0012(), 1e6, [0.0, 5.0])
    np.testing.assert_allclose(p_gpu[["cl", "log10_cd", "cm"]], p_cpu[["cl", "log10_cd", "cm"]], atol=1e-5)
