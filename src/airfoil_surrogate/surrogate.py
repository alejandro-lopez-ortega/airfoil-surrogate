"""The served model: the five fold networks as one, and a polar from coordinates.

Surrogate.load reads every fold<k>.pt in a folder; predict averages the members
in each network's own output space (so cd is averaged as log10_cd: a geometric
mean) and returns their spread beside it. predict_polar goes from a .dat file's
coordinates to a polar: CST-18 fit, feature frame, networks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from airfoil_surrogate.bundle import load_bundle, predict
from airfoil_surrogate.features import (
    ALPHA_RANGE,
    CST_COLS,
    FEATURES,
    RE_RANGE,
    TARGETS,
    OutsideTrainingGrid,
)
from airfoil_surrogate.geometry import fit_cst18


class Surrogate:
    def __init__(self, members: list, device: torch.device):
        self.members = members          # [(model, sc, bundle), ...], index k = fold k
        self.device = device

    @classmethod
    def load(cls, model_dir, device="cpu") -> Surrogate:
        device = torch.device(device)
        files = sorted(Path(model_dir).glob("fold*.pt"))
        # TODO 1a: refuse an empty folder, and refuse stems that aren't exactly
        #          fold0, fold1, ..., fold{k-1} -- so members=[k] always means fold k.
        if not files:
            raise ValueError(f"No fold*.pt files found in {model_dir}")
        expected_stems = [f"fold{i}.pt" for i in range(len(files))]
        actual_stems = [f.name for f in files]
        if expected_stems != actual_stems:
            raise ValueError(f"Expected fold files {expected_stems}, but found {actual_stems}")
        members = [load_bundle(f, device) for f in files]
        # TODO 1b: every bundle must agree on features, targets, hidden and data_version.
        #          Five networks that don't agree are not one model. Name what differs.
        first_bundle = members[0][2]
        for i, (_, _, bundle) in enumerate(members[1:], start=1):
            for key in ["features", "targets", "hidden", "data_version"]:
                if bundle[key] != first_bundle[key]:
                    raise ValueError(f"{files[i].name} differs from {files[0].name} in {key}: {bundle[key]} vs {first_bundle[key]}")
        return cls(members, device)

    @property
    def n_members(self) -> int:
        return len(self.members)

    @property
    def data_version(self) -> str:
        return self.members[0][2]["data_version"]

    @property
    def commit(self) -> str:
        return self.members[0][2]["commit"]

    @property
    def hidden(self) -> list[int]:
        return self.members[0][2]["hidden"]

    def _which(self, members) -> list[int]:
        return list(range(self.n_members)) if members is None else list(members)

    def predict_members(self, features: pd.DataFrame, members=None) -> np.ndarray:
        """(k, n, 3) in original units, one slice per member used."""
        # TODO 2: for each member index: its OWN standardiser transforms the features,
        #         predict() runs the network, its OWN standardiser inverse-transforms.
        #         Same steps as bundle.predict_bundle, without reloading the file.
        #         np.stack the results.
        idx = self._which(members)
        results = []
        for i in idx:
            model, sc, _ = self.members[i]
            X = torch.as_tensor(sc.transform_features(features), dtype=torch.float32, device=self.device)
            results.append(sc.inverse_transform_targets(predict(model, X)))
        return np.stack(results)

    def predict(self, features: pd.DataFrame, members=None) -> tuple[np.ndarray, np.ndarray]:
        """(mean, spread), each (n, 3). Spread: std over members, ddof=0, so 0 for one member."""
        y = self.predict_members(features, members)
        return y.mean(axis=0), y.std(axis=0)

    def y_range(self, members=None) -> tuple[np.ndarray, np.ndarray]:
        """The widest training range across the members used, per target."""
        idx = self._which(members)
        lo = np.min([self.members[i][2]["y_min"].cpu().numpy() for i in idx], axis=0)
        hi = np.max([self.members[i][2]["y_max"].cpu().numpy() for i in idx], axis=0)
        return lo, hi


def features_frame(cst_row: dict, re: float, alphas) -> pd.DataFrame:
    """The 20 FEATURES columns, in order, one row per alpha."""
    alphas = np.asarray(alphas, dtype=np.float64)
    cols = {c: np.full(len(alphas), cst_row[c], dtype=np.float64) for c in CST_COLS}
    cols["log10_re"] = np.full(len(alphas), np.log10(re))
    cols["alpha"] = alphas
    return pd.DataFrame(cols)[FEATURES]


def predict_polar(surrogate: Surrogate, coords, re: float, alphas, *,
                  name: str = "af", members=None) -> tuple[pd.DataFrame, dict]:
    """A polar from coordinates. alpha in degrees from the chord line of the
    normalised section; norm_rotation_deg says how far the file's x-axis is from it."""
    alphas = np.asarray(alphas, dtype=np.float64)
    # TODO 3a: refuse alphas outside ALPHA_RANGE and re outside RE_RANGE with a
    #          ValueError that quotes the offending value and the range.
    lo, hi = ALPHA_RANGE
    bad = alphas[~np.isfinite(alphas) | (alphas < lo) | (alphas > hi)]
    if bad.size:
        raise OutsideTrainingGrid(f"alpha {bad.tolist()} outside {ALPHA_RANGE} degrees")
    if not (np.isfinite(re) and RE_RANGE[0] <= re <= RE_RANGE[1]):
        raise OutsideTrainingGrid(f"Re {re} outside {RE_RANGE}")

    row, _ = fit_cst18(np.asarray(coords, dtype=np.float64), name)
    mean, spread = surrogate.predict(features_frame(row, re, alphas), members)

    polar = pd.DataFrame({"alpha": alphas})
    for i, t in enumerate(TARGETS):
        polar[t] = mean[:, i]
        polar[f"{t}_spread"] = spread[:, i]
    polar["cd"] = 10 ** polar["log10_cd"]
    # TODO 3b: polar["out_of_range"] -- True where any of the three means is outside
    #          surrogate.y_range(members).
    y_lo, y_hi = surrogate.y_range(members)
    polar["out_of_range"] = np.any((mean < y_lo) | (mean > y_hi), axis=1)

    weights = np.array([row[c] for c in CST_COLS[:16]])     # the 16 surface weights
    diagnostics = {
        "norm_rotation_deg": row["norm_rotation_deg"],
        "fit_max_dy": row["fit_max_dy"],
        "te_thickness_pinned": row["te_thickness"] == 0.0,
        "max_abs_weight": float(np.abs(weights).max()),
        "weights_flag": bool(np.abs(weights).max() > 2),
        "n_members": len(surrogate._which(members)),
        "data_version": surrogate.data_version,
        "commit": surrogate.commit,
    }
    return polar, diagnostics