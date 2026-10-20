"""configs/train.toml and scripts/train_config.py: the file is in charge.

M4 week 2 moved every training parameter into one TOML file. These tests pin
what that bought: the file parses, every model table resolves, the frozen
decisions (v0 never redefined, the sweep's winner as shipped) are what the
file says, and the old names in the scripts are read from the file rather than
written in the code.
"""
from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import train_config as tc
from train_gbm import EARLY_STOPPING_ROUNDS, GBM_PARAMS, SEED, VAL_FRACTION
from versions import DATA_VERSION, MANIFESTS

ROOT = Path(__file__).resolve().parents[1]
KINDS = {"gbm", "linear", "mlp"}


def test_the_file_parses_and_is_the_one_the_code_reads(repo_root):
    path = repo_root / "configs" / "train.toml"
    with path.open("rb") as f:
        raw = tomllib.load(f)
    assert tc.CONFIG_PATH == Path("configs/train.toml")
    assert raw == tc.CONFIG
    assert set(raw) == {"protocol", "models"}


def test_protocol_has_the_shared_values():
    p = tc.PROTOCOL
    assert {"data_version", "seed", "val_fraction", "stop_metric"} <= set(p)
    assert isinstance(p["seed"], int)
    assert 0 < p["val_fraction"] < 1
    assert p["stop_metric"] in ("val_mae", "val_loss")
    assert p["data_version"] in MANIFESTS


def test_every_model_table_resolves():
    assert set(tc.MODELS) >= {"gbm", "linear", "mlp", "mlp_tuned", "mlp_tuned_clamp"}
    for name in tc.MODELS:
        cfg = tc.model_config(name)
        assert cfg["kind"] in KINDS, name
        assert isinstance(cfg["params"], dict), name
        assert isinstance(cfg["clamp"], bool), name
        if cfg["kind"] == "mlp":
            assert set(cfg["params"]) >= {"hidden", "lr", "weight_decay", "batch_size",
                                          "max_epochs", "patience"}, name
        if cfg["kind"] == "gbm":
            assert "early_stopping_rounds" in cfg and "n_estimators" in cfg["params"], name


def test_the_frozen_decisions_are_what_the_file_says():
    # v0, frozen 21 Sep and never redefined; the sweep's winner, 25 Sep (NOTES).
    assert tc.model_config("mlp")["params"]["hidden"] == [256, 256, 256]
    tuned = tc.model_config("mlp_tuned")
    assert tuned["params"]["hidden"] == [1024] * 5
    assert tuned["params"]["weight_decay"] == pytest.approx(1e-2)
    assert tuned["clamp"] is False
    # the clamp variant is the same network with its outputs clipped, by params_of
    clamp = tc.model_config("mlp_tuned_clamp")
    assert clamp["params"] == tuned["params"] and clamp["clamp"] is True
    assert "params_of" in tc.MODELS["mlp_tuned_clamp"]
    assert "params" not in tc.MODELS["mlp_tuned_clamp"]


def test_model_config_returns_a_copy():
    a = tc.model_config("mlp_tuned")
    a["params"]["hidden"].append(1)
    a["clamp"] = True
    b = tc.model_config("mlp_tuned")
    assert b["params"]["hidden"] == [1024] * 5 and b["clamp"] is False


def test_model_config_refuses_an_unknown_name_and_a_double_params(monkeypatch):
    with pytest.raises(KeyError, match="no \\[models.nope\\]"):
        tc.model_config("nope")
    monkeypatch.setitem(tc.MODELS, "bad", {"kind": "mlp", "params_of": "mlp", "params": {}})
    with pytest.raises(AssertionError, match="params or params_of"):
        tc.model_config("bad")


def test_the_scripts_read_their_old_names_from_the_file():
    p = tc.PROTOCOL
    assert SEED == p["seed"] and VAL_FRACTION == p["val_fraction"]
    assert DATA_VERSION == p["data_version"]
    gbm = tc.model_config("gbm")
    assert GBM_PARAMS == dict(gbm["params"], random_state=p["seed"])
    assert EARLY_STOPPING_ROUNDS == gbm["early_stopping_rounds"]
    tm = pytest.importorskip("train_mlp")
    assert tm.MLP_PARAMS == tc.model_config("mlp")["params"]
    assert tm.MLP_TUNED == tc.model_config("mlp_tuned")["params"]
    assert tm.STOP_METRIC == p["stop_metric"]


def test_a_changed_file_changes_what_resolves(tmp_path):
    """Week 2 Monday's control, as a test: hidden = [8] in a copy of the file,
    and train_config.py run from a folder that holds that copy, resolves to [8].
    The repo's own file is never touched."""
    src = (ROOT / "configs" / "train.toml").read_text()
    assert src.count("hidden = [256, 256, 256]") == 1
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "train.toml").write_text(
        src.replace("hidden = [256, 256, 256]", "hidden = [8]"))
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "train_config.py")],
                       cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    mlp_line = next(line for line in r.stdout.splitlines() if line.startswith("mlp "))
    assert "'hidden': [8]" in mlp_line
    tuned_line = next(line for line in r.stdout.splitlines() if line.startswith("mlp_tuned "))
    assert "'hidden': [1024, 1024, 1024, 1024, 1024]" in tuned_line
