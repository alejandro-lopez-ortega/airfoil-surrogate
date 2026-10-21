"""The QC math kernels (scripts/qc_polars.py) against polars with a known answer.

These are the functions the data card's numbers come from. Each takes plain
numpy arrays of converged points sorted by alpha and returns plain numbers, so
each can be tested on a synthetic polar whose answer is known exactly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import qc_polars as qc

ALPHA = np.arange(-5.0, 15.5, 0.5)       # the real grid, 41 points


# --- zigzag ---------------------------------------------------------------------

def test_zigzag_is_zero_on_a_straight_line():
    ratio, amp = qc.zigzag(ALPHA, 0.11 * ALPHA + 0.3)
    assert ratio == pytest.approx(0.0, abs=1e-9)
    assert amp == pytest.approx(0.0, abs=1e-9)


def test_zigzag_is_one_on_a_pure_sawtooth():
    y = 0.5 + 0.05 * np.where(np.arange(len(ALPHA)) % 2 == 0, 1.0, -1.0)
    ratio, amp = qc.zigzag(ALPHA, y)
    assert ratio == pytest.approx(1.0)
    assert amp == pytest.approx(0.1)        # mean|d2| / 2 = 0.2 / 2


def test_zigzag_ignores_triples_across_a_gap():
    # A straight line with dropouts scores 0.21 if the gaps are not excluded
    # (NOTES, 12 Sep). With the gaps excluded it must still read 0.
    keep = np.ones(len(ALPHA), bool)
    keep[[3, 4, 10, 17, 18, 19, 30]] = False
    a, y = ALPHA[keep], (0.11 * ALPHA + 0.3)[keep]
    ratio, _ = qc.zigzag(a, y)
    assert ratio == pytest.approx(0.0, abs=1e-9)


def test_zigzag_needs_two_evenly_spaced_triples():
    assert np.isnan(qc.zigzag([0.0, 1.0], [0.0, 1.0])[0])
    assert np.isnan(qc.zigzag([0.0, 1.0, 3.0, 7.0], [0.0, 1.0, 0.0, 1.0])[0])


# --- valley_depth -----------------------------------------------------------------

def test_valley_depth_zero_for_monotone_and_single_peak():
    assert qc.valley_depth(np.linspace(-0.5, 1.4, 41)) == 0.0
    cl = np.concatenate([np.linspace(0, 1.4, 30), np.linspace(1.4, 1.0, 11)])
    assert qc.valley_depth(cl) == 0.0


def test_valley_depth_measures_a_dip_between_two_rises():
    # CL rises, falls by 0.15, then climbs past the first peak: fx79w660a's shape.
    cl = np.array([0.1, 0.2, 0.25, 0.10, 0.12, 0.3, 0.5])
    assert qc.valley_depth(cl) == pytest.approx(0.15)


def test_valley_depth_short_input():
    assert qc.valley_depth([0.1, 0.2]) == 0.0


# --- cl_peak, linear_slope, cd_minimum, cd_sign_changes ------------------------------

def test_cl_peak_first_of_ties_and_rows_above():
    a = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    cl = np.array([0.1, 0.5, 0.9, 0.9, 0.7])
    cl_max, a_clmax, above = qc.cl_peak(a, cl)
    assert (cl_max, a_clmax, above) == (0.9, 2.0, 2)       # tie -> lower alpha
    cl_max, a_clmax, above = qc.cl_peak(a[:2], cl[:2])      # too few points
    assert np.isnan(cl_max) and np.isnan(a_clmax) and above == -1


def test_linear_slope_recovers_an_exact_line_inside_the_window():
    slope, n, r2 = qc.linear_slope(ALPHA, 0.11 * ALPHA + 0.3)
    assert slope == pytest.approx(0.11)
    assert n == 13                                  # -2 ... 4 at 0.5 deg
    assert r2 == pytest.approx(1.0)


def test_linear_slope_uses_only_the_window():
    cl = 0.11 * ALPHA + 0.3
    cl[ALPHA > 6] = 2.0                             # garbage outside the window
    slope, n, r2 = qc.linear_slope(ALPHA, cl)
    assert slope == pytest.approx(0.11) and r2 == pytest.approx(1.0)


def test_linear_slope_too_few_points():
    a = np.array([5.0, 6.0, 7.0, 8.0])             # none in the window
    slope, n, r2 = qc.linear_slope(a, 0.1 * a)
    assert np.isnan(slope) and n == 0 and np.isnan(r2)


def test_cd_minimum_of_a_bucket():
    cd = 0.006 + 0.0003 * (ALPHA - 1.0) ** 2
    assert qc.cd_minimum(ALPHA, cd) == (pytest.approx(0.006), 1.0)


def test_cd_sign_changes_unimodal_flat_and_wandering():
    bucket = 0.006 + 0.0003 * (ALPHA - 1.0) ** 2
    assert qc.cd_sign_changes(bucket) == 1
    flat_then_rise = np.array([0.01, 0.01, 0.01, 0.02, 0.03])
    assert qc.cd_sign_changes(flat_then_rise) == 0          # flat steps are not changes
    assert qc.cd_sign_changes(np.array([0.01, 0.02, 0.01, 0.02, 0.01])) == 3
    assert qc.cd_sign_changes(np.array([0.01, 0.02])) == -1


# --- qc_group: schema invariance ----------------------------------------------------

def _group(n_conv: int) -> pd.DataFrame:
    d = pd.DataFrame({"alpha": ALPHA, "cl": 0.11 * ALPHA, "cd": 0.006 + 1e-4 * ALPHA ** 2,
                      "converged": False})
    d.loc[: n_conv - 1, "converged"] = True
    return d


def test_qc_group_returns_the_same_keys_with_two_or_forty_converged_rows():
    full = qc.qc_group(_group(41))
    sparse = qc.qc_group(_group(2))
    assert set(full) == set(sparse)
    assert sparse["n_converged"] == 2
    assert all(np.isnan(sparse[k]) for k in qc.STAT_KEYS)
    assert full["n_converged"] == 41 and full["slope_linear"] == pytest.approx(0.11)
