"""Calibration: do the page's two confidence signals say anything about error?

M6 week 1, block 5. The page shows, beside every polar, (a) how much the served
networks disagree and (b) the closest training airfoil and its distance. The
README says neither has been checked against error. This script checks both,
on airfoils the networks never saw.

    uv run scripts/calibrate_confidence.py distance   # seconds, no GPU
    uv run scripts/calibrate_confidence.py nested     # ~15 min on the GPU; resumable
    uv run scripts/calibrate_confidence.py band       # seconds, reads what nested wrote

distance  For every airfoil: its distance to the closest airfoil its own fold's
          network trained on (the train split, as run_cv drew it), beside that
          network's committed out-of-fold error (results/m3_oof_mlp_tuned_<v>).
          Nothing is retrained.
          GATE first: with the leading-edge term switched off, the counts must
          reproduce results/m3_leak_v2.txt (81 airfoils within 0.002 chord of an
          airfoil in another fold, 417 within 0.005).

nested    For each fold k, four networks are trained without it: each leaves out
          one more of the other four folds, exactly as the served five each
          leave out one. Their average and their spread are then scored on fold
          k, which none of them saw. That is the served model's situation on a
          new shape, which the committed predictions cannot show (every corpus
          airfoil trained four of the five served networks).
          Same network (configs/train.toml [models.mlp_tuned]), same seed, same
          trainer (train_mlp.fit_predict_mlp), same validation carve-out
          (train_gbm.split_train_val). 5 x 4 = 20 networks. One file per fold
          under results/m6_nested_<v>/: rerun and the finished folds are skipped.

band      Reads the nested predictions. GATE first: one network's cl MAE should be
          a little worse than the committed 0.0337 (it trained on 3/5 of the
          airfoils, not 4/5). Then: the average against one network; whether the
          spread ranks the errors; how big the typical error is against the
          typical spread; error by distance for the average.

Distance is the page's (airfoil_surrogate.corpus): the largest gap between two
CST surfaces, either surface, anywhere along the chord, leading-edge term
included, trailing-edge thickness left out. Geometry only; it says nothing about
error until this script says otherwise.

Run from the repo root, from a committed tree (the reports record the commit and
whether the tree was clean, as run_cv does).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from airfoil_surrogate import corpus
from airfoil_surrogate.features import CST_COLS
from train_config import PROTOCOL, model_config
from train_gbm import DATASET, SEED, TARGETS, git_hash, split_train_val
from versions import DATA_VERSION, RESULTS, versioned

assert CST_COLS == corpus.PARAMS, "corpus and features disagree on the 18 CST columns' order"

OOF = versioned("m3_oof_mlp_tuned", "parquet")          # the served networks' committed predictions
NESTED_DIR = RESULTS / f"m6_nested_{DATA_VERSION}"
NESTED_OOF = versioned("m6_nested_oof", "parquet")
LEAK_GATE = {0.002: 81, 0.005: 417}                     # results/m3_leak_v2.txt
BINS = [0.0, 0.002, 0.005, 0.01, 0.02, np.inf]          # fraction of chord; first two = corpus.SAME_SECTION, CLOSE_RELATIVE
LE = CST_COLS.index("le_weight")


def stop(msg: str) -> None:
    sys.exit(f"\nSTOP: {msg}")


def tree_dirty() -> bool:
    out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                         capture_output=True, text=True, check=False).stdout
    return bool(out.strip())


def header(title: str) -> str:
    dirty = tree_dirty()
    return (f"# {title}\n\n- commit `{git_hash()}`{' **(uncommitted changes: not citable)**' if dirty else ''}\n"
            f"- data `{DATASET}`\n")


# ---------------------------------------------------------------------------
# shapes and distances
# ---------------------------------------------------------------------------
def load_rows() -> pd.DataFrame:
    if not DATASET.exists():
        stop(f"{DATASET} not found. Run from the repo root, after dvc pull.")
    return as_str(pd.read_parquet(DATASET))


def as_str(df: pd.DataFrame) -> pd.DataFrame:
    """Airfoil names as plain strings: a categorical column would group and map differently."""
    return df.assign(airfoil=df["airfoil"].astype(str))


def per_airfoil(df: pd.DataFrame) -> pd.DataFrame:
    """One row per airfoil, in first-appearance order: fold and the 18 CST numbers."""
    g = df.groupby("airfoil", sort=False)
    if (g[CST_COLS].nunique() > 1).any().any():
        stop("an airfoil has more than one set of CST parameters in the dataset")
    if (g["fold"].nunique() > 1).any():
        stop("an airfoil sits in more than one fold")
    return g[CST_COLS + ["fold"]].first()


def surfaces(af: pd.DataFrame, le: bool = True) -> np.ndarray:
    p = af[CST_COLS].to_numpy(np.float64).copy()
    if not le:
        p[:, LE] = 0.0                                  # leak_check's measure: no leading-edge term
    return corpus.surfaces(p, te=False)


def nearest(S: np.ndarray, names: np.ndarray, src: np.ndarray, ref: np.ndarray):
    """For each src index: (distance to the closest ref, its name). src and ref are disjoint."""
    d = cdist(S[src], S[ref], metric="chebyshev")
    j = d.argmin(axis=1)
    return d[np.arange(len(src)), j], names[ref][j]


def train_airfoils(df: pd.DataFrame, k: int) -> set:
    """The airfoils fold k's served network was trained on: run_cv's train split, not its val."""
    train, _ = split_train_val(df[df["fold"] != k])
    return set(train["airfoil"])


def distances(df: pd.DataFrame) -> pd.DataFrame:
    af = per_airfoil(df)
    names = af.index.to_numpy()
    fold = af["fold"].to_numpy()
    S, S0 = surfaces(af), surfaces(af, le=False)
    out = pd.DataFrame(index=af.index)
    out["fold"] = fold
    for k in np.unique(fold):
        src = np.flatnonzero(fold == k)
        other = np.flatnonzero(fold != k)
        trained = train_airfoils(df, k)
        tr = np.flatnonzero(np.isin(names, list(trained)))
        assert len(tr) and not set(names[src]) & trained, f"fold {k}: train split overlaps its test fold"
        out.loc[names[src], "d_train"], out.loc[names[src], "nearest_train"] = nearest(S, names, src, tr)
        out.loc[names[src], "d_other"], _ = nearest(S, names, src, other)
        out.loc[names[src], "d_other_noLE"], _ = nearest(S0, names, src, other)
    return out


def gate_leak(dist: pd.DataFrame) -> str:
    lines, ok = [], True
    for t, want in LEAK_GATE.items():
        got = int((dist["d_other_noLE"] < t).sum())
        ok &= got == want
        lines.append(f"within {t} chord of an airfoil in another fold, no LE term: {got} (leak_check: {want})")
    text = "\n".join(lines)
    print(f"GATE, the distance against results/m3_leak_v2.txt\n{text}")
    if not ok:
        stop("the counts don't reproduce leak_check. The distance or the fold join differs: send this to Claude.")
    print("GATE PASSED\n")
    return text


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------
def abs_errors(rows: pd.DataFrame, pred: dict[str, np.ndarray]) -> pd.DataFrame:
    """Per-row absolute errors; cd also in original units."""
    e = rows[["airfoil", "re", "alpha", "fold"]].copy()
    for t in TARGETS:
        e[t] = np.abs(np.asarray(pred[t]) - rows[t].to_numpy())
    e["cd"] = np.abs(10 ** np.asarray(pred["log10_cd"]) - 10 ** rows["log10_cd"].to_numpy())
    return e


def by_distance(err: pd.DataFrame, dist: pd.Series, label: str) -> pd.DataFrame:
    """Row-weighted MAE by the distance bin of each row's airfoil."""
    d = err["airfoil"].map(dist)
    assert d.notna().all(), "an airfoil has no distance"
    b = pd.cut(d, BINS, right=False)
    per_af = err.groupby("airfoil")["cl"].mean()
    tab = err.assign(bin=b).groupby("bin", observed=True).agg(
        airfoils=("airfoil", "nunique"), rows=("cl", "size"),
        cl=("cl", "mean"), cd=("cd", "mean"), cm=("cm", "mean"))
    tab["median airfoil cl MAE"] = err.assign(bin=b).groupby("bin", observed=True)["airfoil"].apply(
        lambda s: per_af.loc[s.unique()].median())
    tab.index = [f"{iv.left:g}–{iv.right:g}" for iv in tab.index]
    tab.index.name = f"{label} (chord)"
    return tab


def fmt(tab: pd.DataFrame) -> str:
    tab = tab.copy()
    for c in tab.columns:
        if pd.api.types.is_integer_dtype(tab[c]):
            tab[c] = tab[c].map("{:,}".format)
    return tab.to_markdown(floatfmt=".4g")


# ---------------------------------------------------------------------------
# distance
# ---------------------------------------------------------------------------
def cmd_distance(_args) -> None:
    df = load_rows()
    print(f"{len(df):,} rows, {df['airfoil'].nunique()} airfoils, data {DATA_VERSION}\n")
    dist = distances(df)
    gate = gate_leak(dist)

    if not OOF.exists():
        stop(f"{OOF} not found")
    oof = as_str(pd.read_parquet(OOF))
    err = abs_errors(oof, {t: oof[f"{t}_pred"].to_numpy() for t in TARGETS})
    per_af = err.groupby("airfoil")[["cl", "cd", "cm", "log10_cd"]].mean()
    per_af["rows"] = err.groupby("airfoil").size()
    table = dist.join(per_af, how="inner")
    assert len(table) == len(dist), "the predictions and the dataset have different airfoils"

    w = table["cl"] * table["rows"]
    leak_rows = []
    for t in (corpus.SAME_SECTION, corpus.CLOSE_RELATIVE):
        on, off = table["d_other"] < t, table["d_other_noLE"] < t
        leak_rows.append({"within (chord)": t, "airfoils, LE term on": int(on.sum()),
                          "airfoils, LE term off (leak_check)": int(off.sum()),
                          "cl MAE without them, LE on": float(w[~on].sum() / table["rows"][~on].sum()),
                          "cl MAE without them, LE off": float(w[~off].sum() / table["rows"][~off].sum())})
    leak = pd.DataFrame(leak_rows).set_index("within (chord)")
    cl_all = float(w.sum() / table["rows"].sum())
    print(f"twins in another fold, both distances (cl MAE, all airfoils: {cl_all:.4f})\n{leak.to_string()}\n")
    rho = table["d_train"].corr(table["cl"], method="spearman")
    rho_cd = table["d_train"].corr(table["log10_cd"], method="spearman")
    rho_cm = table["d_train"].corr(table["cm"], method="spearman")
    tab = by_distance(err, dist["d_train"], "distance to closest training airfoil")
    q = table["d_train"].quantile([0.1, 0.5, 0.9])

    print(f"distance to the closest airfoil the network trained on: "
          f"10% {q[0.1]:.4f}, median {q[0.5]:.4f}, 90% {q[0.9]:.4f} chord\n")
    print(f"out-of-fold error by that distance (mlp_tuned, the served networks)\n{tab.to_string()}\n")
    print(f"rank correlation, per airfoil, distance against MAE: cl {rho:.3f}   "
          f"log10_cd {rho_cd:.3f}   cm {rho_cm:.3f}   (guess 1 is the cl one)")

    out_csv = versioned("m6_calibration_airfoils", "csv")
    table.to_csv(out_csv, index_label="airfoil", float_format="%.6g")
    out_md = versioned("m6_calibration_distance", "md")
    out_md.write_text(
        header("Calibration, part 1: distance to the closest training airfoil against error")
        + f"- predictions `{OOF}` (each airfoil scored by the network that never saw it)\n"
        f"- distance: the page's measure (corpus.py), LE term included, TE thickness excluded; "
        f"to the train split of that airfoil's fold, as run_cv drew it\n- per-airfoil table: `{out_csv}`\n\n"
        f"## Gate\n\n{gate.replace(chr(10), '  ' + chr(10))}\n\n"
        f"## The leak check, with the page's distance\n\nAirfoils with a twin in another fold. "
        f"cl MAE over all airfoils: {cl_all:.4f}.\n\n{fmt(leak)}\n\n"
        f"## Error by distance\n\nDistance quantiles: 10 % {q[0.1]:.4f}, median {q[0.5]:.4f}, "
        f"90 % {q[0.9]:.4f} chord.\n\n{fmt(tab)}\n\n"
        f"Rank correlation, per airfoil, distance against MAE: cl {rho:.3f}, log10_cd {rho_cd:.3f}, "
        f"cm {rho_cm:.3f}.\n")
    print(f"\nwrote {out_md}\nwrote {out_csv}")


# ---------------------------------------------------------------------------
# nested
# ---------------------------------------------------------------------------
def cmd_nested(args) -> None:
    from train_mlp import fit_predict_mlp  # torch loads only here

    cfg = model_config("mlp_tuned")
    if cfg["kind"] != "mlp":
        stop("[models.mlp_tuned] is not an MLP")
    params, metric = cfg["params"], PROTOCOL["stop_metric"]
    if tree_dirty():
        print("WARNING: uncommitted changes -- commit first, or these networks are not citable\n")

    df = load_rows()
    folds = sorted(df["fold"].unique())
    NESTED_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    for k in folds:
        path = NESTED_DIR / f"outer{k}.parquet"
        if path.exists() and not args.force:
            print(f"outer fold {k}: {path} exists, skipped")
            continue
        test = df[df["fold"] == k]
        frame = test[["airfoil", "re", "alpha", "fold"] + TARGETS].copy()
        log = {"commit": git_hash(), "dirty": tree_dirty(), "params": params, "clamp": cfg["clamp"],
           "seed": SEED, "members": []}
        for i, j in enumerate(f for f in folds if f != k):
            train, val = split_train_val(df[(df["fold"] != k) & (df["fold"] != j)])
            for part in (train, val):
                assert not set(part["airfoil"]) & set(test["airfoil"]), f"outer {k}, member {j}: leak"
            t0 = time.perf_counter()
            preds, hist = fit_predict_mlp(train, val, test, seed=SEED, params=params,
                                          clamp=cfg["clamp"])
            best = int(hist.loc[hist[metric].idxmin(), "epoch"])
            for t in TARGETS:
                frame[f"{t}_m{i}"] = preds[t]          # member slot i; which fold it left out is in the .json
            cl_mae = float(np.abs(preds["cl"] - test["cl"].to_numpy()).mean())
            log["members"].append({"held_out": int(j), "train_airfoils": int(train["airfoil"].nunique()),
                                   "val_airfoils": int(val["airfoil"].nunique()), "best_epoch": best,
                                   "seconds": round(time.perf_counter() - t0, 1), "cl_mae": cl_mae})
            print(f"outer fold {k}, member without fold {j}: {train['airfoil'].nunique()} train / "
                  f"{val['airfoil'].nunique()} val airfoils, best epoch {best}, "
                  f"{time.perf_counter() - t0:.0f} s, cl MAE on fold {k}: {cl_mae:.4f}")
        frame.to_parquet(path, index=False)
        path.with_suffix(".json").write_text(json.dumps(log, indent=1))
        print(f"  wrote {path}   ({time.perf_counter() - t_all:.0f} s so far)\n")

    parts = [pd.read_parquet(NESTED_DIR / f"outer{k}.parquet") for k in folds]
    oof = pd.concat(parts, ignore_index=True)
    assert len(oof) == len(df) and not oof.duplicated(["airfoil", "re", "alpha"]).any(), \
        "the nested predictions don't cover every row exactly once"
    assert oof.notna().all().all(), "a member column is missing for some fold"
    oof.to_parquet(NESTED_OOF, index=False)
    print(f"wrote {NESTED_OOF}: {len(oof):,} rows. Next: band")


# ---------------------------------------------------------------------------
# band
# ---------------------------------------------------------------------------
def members(oof: pd.DataFrame, t: str) -> np.ndarray:
    cols = sorted(c for c in oof.columns if c.startswith(f"{t}_m"))
    return oof[cols].to_numpy(np.float64)                # (n rows, members per row)


def cmd_band(_args) -> None:
    if not NESTED_OOF.exists():
        stop(f"{NESTED_OOF} not found: run `nested` first")
    oof = as_str(pd.read_parquet(NESTED_OOF))
    Y = {t: members(oof, t) for t in TARGETS}
    m = Y["cl"].shape[1]
    mean = {t: Y[t].mean(axis=1) for t in TARGETS}      # as surrogate.py: in each target's own space
    spread = {t: Y[t].std(axis=1) for t in TARGETS}     # ddof=0, as surrogate.py

    # gate: one network against the committed served networks
    ref = pd.read_parquet(OOF, columns=["cl", "cl_pred"])
    ref_cl = float(np.abs(ref["cl_pred"] - ref["cl"]).mean())
    logs = [json.loads(f.read_text()) for f in sorted(NESTED_DIR.glob("outer*.json"))]
    per_net = [mb["cl_mae"] for lg in logs for mb in lg["members"]]
    one_cl = float(np.abs(Y["cl"] - oof["cl"].to_numpy()[:, None]).mean())
    print(f"GATE: one network's cl MAE, on the fold none of the {m} saw: {one_cl:.4f} "
          f"({len(per_net)} networks, each on its unseen fold: {min(per_net):.4f}–{max(per_net):.4f})\n"
          f"      the served networks, committed (trained on 4/5 of the airfoils, not 3/5): {ref_cl:.4f}")
    if one_cl < ref_cl:
        stop("networks trained on fewer airfoils score better than the served ones: "
             "suspect a leak between folds. Send this to Claude.")
    if one_cl > 0.041:
        stop("far worse than fewer airfoils explain (expected under 0.041). Send this to Claude.")
    print("GATE PASSED: a little worse, as fewer airfoils predict\n")

    # the average against one network: the best, the typical and the worst of the four on each fold
    rows = []
    fold = oof["fold"].to_numpy()
    for t in TARGETS + ["cd"]:
        if t == "cd":
            truth = 10 ** oof["log10_cd"].to_numpy()
            E, e_avg = np.abs(10 ** Y["log10_cd"] - truth[:, None]), np.abs(10 ** mean["log10_cd"] - truth)
        else:
            E, e_avg = np.abs(Y[t] - oof[t].to_numpy()[:, None]), np.abs(mean[t] - oof[t].to_numpy())
        best = worst = 0.0
        for k in np.unique(fold):                      # pick each fold's best and worst network on this target
            per_member = E[fold == k].sum(axis=0)
            best += per_member.min()
            worst += per_member.max()
        one, avg = float(E.mean()), float(e_avg.mean())
        best, worst = best / len(E), worst / len(E)
        rows.append({"target": t, "best network": best, "typical network": one, "worst network": worst,
                     f"average of {m}": avg, "% vs typical": 100 * (avg / one - 1),
                     "% vs worst": 100 * (avg / worst - 1)})
    avg_tab = pd.DataFrame(rows).set_index("target")
    print(f"MAE on the unseen fold (best and worst: of the {m} on each fold, picked after scoring)\n"
          f"{avg_tab.to_string()}\n")

    # the band
    band_rows, quint = [], None
    for t in TARGETS:
        err = np.abs(mean[t] - oof[t].to_numpy())
        s = spread[t]
        e = pd.DataFrame({"airfoil": oof["airfoil"], "err": err, "s": s})
        per_af = e.groupby("airfoil")[["err", "s"]].mean()
        band_rows.append({
            "target": t,
            "rank corr, rows": pd.Series(err).corr(pd.Series(s), method="spearman"),
            "rank corr, airfoils": per_af["err"].corr(per_af["s"], method="spearman"),
            "median error / median spread": float(np.median(err) / np.median(s)),
            "error ≤ spread": float((err <= s).mean()),
            "error ≤ 2 × spread": float((err <= 2 * s).mean()),
            # the factor k for which error ≤ k × spread on 68 % and 95 % of rows: what turns the band into an interval
            "k for 68 %": float(np.quantile(err / np.maximum(s, 1e-12), 0.68)),
            "k for 95 %": float(np.quantile(err / np.maximum(s, 1e-12), 0.95)),
        })
        if t == "cl":
            qb = pd.qcut(s, 5, labels=False)
            quint = e.assign(q=qb).groupby("q").agg(
                rows=("err", "size"), lo=("s", "min"), hi=("s", "max"),
                **{"mean spread": ("s", "mean"), "cl MAE": ("err", "mean")})
            quint["MAE / spread"] = quint["cl MAE"] / quint["mean spread"]
            quint.index = [f"{i + 1} ({r.lo:.4f}–{r.hi:.4f})" for i, r in zip(quint.index, quint.itertuples(), strict=True)]
            quint = quint.drop(columns=["lo", "hi"])
            quint.index.name = "spread quintile (cl)"
    band = pd.DataFrame(band_rows).set_index("target")
    print(f"does the spread track the error of the average?\n{band.to_string()}\n")
    print(f"cl error by spread quintile\n{quint.to_string()}\n")

    # distance, for the average: to anything its members could have seen (the other folds)
    df = load_rows()
    dist = distances(df)
    err_avg = abs_errors(oof, mean)
    dtab = by_distance(err_avg, dist["d_other"], "distance to closest airfoil in the other folds")
    rho = err_avg.groupby("airfoil")["cl"].mean().corr(dist["d_other"], method="spearman")
    print(f"the average's error by distance to the other folds\n{dtab.to_string()}\n"
          f"rank correlation, per airfoil: {rho:.3f}")

    log = logs[0]
    out = versioned("m6_calibration_band", "md")
    out.write_text(
        header("Calibration, part 2: the band and the average, on airfoils none of the networks saw")
        + f"- nested predictions `{NESTED_OOF}`; networks trained at commit `{log['commit']}`"
        f"{' (uncommitted changes)' if log['dirty'] else ''}, seed {log['seed']}, params `{log['params']}`\n"
        f"- for each fold, {m} networks trained without it (each also without one more fold), "
        f"scored on it\n\n"
        f"## Gate\n\nOne network's cl MAE on the unseen fold {one_cl:.4f} ({len(per_net)} networks, "
        f"each on its own unseen fold: {min(per_net):.4f}–{max(per_net):.4f}); the served networks' "
        f"committed {ref_cl:.4f}.\n\n"
        f"## The average against one network\n\nBest and worst: of the {m} networks on each fold, "
        f"picked after scoring, per target.\n\n{fmt(avg_tab)}\n\n"
        f"## Does the spread track the error of the average?\n\nSpread: standard deviation over the "
        f"{m} networks, ddof=0, as surrogate.py computes it. The page's is over five, which on average "
        f"reads about 3 % wider for the same disagreement.\n\n{fmt(band)}\n\n{fmt(quint)}\n\n"
        f"## The average's error by distance to the other folds\n\n{fmt(dtab)}\n\n"
        f"Rank correlation, per airfoil: {rho:.3f}.\n")
    print(f"\nwrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("distance", help="distance against the committed errors (no GPU)")
    n = sub.add_parser("nested", help="train 20 networks, 4 per fold (GPU, ~15 min)")
    n.add_argument("--force", action="store_true", help="retrain folds already written")
    sub.add_parser("band", help="analyse the nested predictions")
    args = ap.parse_args()
    {"distance": cmd_distance, "nested": cmd_nested, "band": cmd_band}[args.cmd](args)


if __name__ == "__main__":
    main()
