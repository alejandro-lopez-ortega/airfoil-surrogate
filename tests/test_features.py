"""The column contract: what every model, script and the serving path agree on."""

from __future__ import annotations

from airfoil_surrogate import features


def test_lists_have_the_documented_shape_and_order():
    assert len(features.CST_COLS) == 18
    assert features.CST_COLS[:8] == [f"u{i}" for i in range(8)]
    assert features.CST_COLS[8:16] == [f"l{i}" for i in range(8)]
    assert features.CST_COLS[16:] == ["le_weight", "te_thickness"]
    assert features.FEATURES == features.CST_COLS + ["log10_re", "alpha"]
    assert len(features.FEATURES) == 20
    assert features.TARGETS == ["cl", "log10_cd", "cm"]


def test_scripts_use_the_package_lists_not_copies():
    import train_gbm

    assert train_gbm.FEATURES is features.FEATURES
    assert train_gbm.TARGETS is features.TARGETS
    assert train_gbm.CST_COLS is features.CST_COLS


def test_ranges_are_the_training_grid():
    # data card v2: alpha -5..15 deg in 0.5 steps; Re 1e5, 3e5, 1e6, 3e6, 1e7.
    # tests/test_serving_gate.py checks the dataset itself agrees.
    assert features.ALPHA_RANGE == (-5.0, 15.0)
    assert features.RE_RANGE == (1e5, 1e7)
