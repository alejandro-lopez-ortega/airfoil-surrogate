"""
Every training parameter is read from configs/train.toml, here and nowhere else.

M4 week 2. Until now the values lived in three scripts (train_gbm.py,
train_mlp.py, versions.py) and the list of models in a fourth (run_cv.py).
They are now one file, which a run can log and a reader can diff. The scripts
keep their old names for the values (SEED, GBM_PARAMS, MLP_PARAMS, ...), so
nothing that imports those names changes.

    from train_config import PROTOCOL, MODELS, model_config

TOML rather than YAML: `tomllib` ships with Python, and PyYAML reads `lr: 1e-3`
as the string "1e-3" (it wants 1.0e-3). TOML reads 1e-3 as a float.

    uv run scripts/train_config.py            # print what the file resolves to
"""

from __future__ import annotations

import copy
import tomllib
from pathlib import Path

CONFIG_PATH = Path("configs/train.toml")      # relative to the repo root, like every path here

with CONFIG_PATH.open("rb") as _f:
    CONFIG = tomllib.load(_f)

PROTOCOL: dict = CONFIG["protocol"]           # shared by every model
MODELS: dict = CONFIG["models"]               # one table per --model name


def model_config(name: str) -> dict:
    """One model's table, ready to use: kind, params, clamp, and anything else
    the table sets. A copy, so a caller that edits it cannot change the next one.

    `params_of = "<other>"` borrows another model's params: two entries that
    must stay the same network (mlp_tuned, mlp_tuned_clamp) cannot drift apart.
    """
    if name not in MODELS:
        raise KeyError(f"no [models.{name}] in {CONFIG_PATH}; it has {sorted(MODELS)}")
    cfg = copy.deepcopy(MODELS[name])
    if "params_of" in cfg:
        assert "params" not in cfg, f"[models.{name}]: give params or params_of, not both"
        cfg["params"] = copy.deepcopy(MODELS[cfg["params_of"]]["params"])
    cfg.setdefault("params", {})
    cfg.setdefault("clamp", False)
    return cfg


if __name__ == "__main__":
    print(f"{CONFIG_PATH}\nprotocol  {PROTOCOL}")
    for _name in MODELS:
        print(f"{_name:<16} {model_config(_name)}")
