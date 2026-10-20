"""
Every model, the same rows, one table.

M3 week 2, Session E6 -- the week-2 gate's last item. Joins every OOF file of
the current data version (versions.py) with NeuralFoil on (airfoil, re, alpha)
and asserts no row is lost, so every number below is a paired comparison.

    uv run scripts/compare_models.py

Writes results/m3_models_<v>.md.

MODELS (any missing file is skipped and said so)
  floor            per-(Re, alpha) training mean -- knows no geometry
  linear           the floor plus a shift linear in the 18 CST weights: thin-
                   airfoil theory written as a baseline (run_cv.fit_predict_linear)
  gbm              LightGBM, near-default, never tuned
  mlp_v0           the pre-registered MLP (MLP_PARAMS), untuned
  mlp_tuned        the sweep's winner (MLP_TUNED)
  mlp_tuned_clamp  the same network, outputs clamped to each fold's training range
  gbm+mlp /2       average of gbm and the best MLP present -- a DIAGNOSTIC, not a
                   model to ship: if it beats both by more than the bar, the two
                   fail in different places (the checklist's "one free row")
  neuralfoil       REFERENCE, not a contest (eval_neuralfoil.py): trained on
                   XFOIL output that very likely includes these sections

FAIRNESS, stated where the table is read: gbm vs mlp_v0 is untuned against
untuned. gbm vs mlp_tuned is untuned against tuned -- the GBM never had a sweep.

WHAT THE SECTIONS ANSWER
  headline         MAE per target, cd in original units, plus p99 and max
  per fold         paired cl differences against the GBM -- signs and sizes;
                   the bar is 0.003
  error correlation  Pearson r of SIGNED errors. High r means two models fail
                   on the same rows -- the error lives in the data or the
                   representation, not the model class (Claude's prediction 5:
                   GBM-MLP on cl > 0.7). Low r means they fail differently.
  splits           cl MAE by Re, by oscillation (cl_zigzag > 0.148, the card's
                   1e7 99th percentile), by post-stall
  lift slope       median dcl/dalpha by Re against truth -- the shape test
  named airfoils   the ones this project keeps meeting
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analyze_cv import ZIGZAG_THRESHOLD, lift_curve_slopes
from train_gbm import TARGETS, git_hash
from versions import DATA_VERSION, RESULTS, versioned

KEY = ["airfoil", "re", "alpha"]
BAR = 0.003
OOFS = {
    "gbm": versioned("m3_oof", "parquet"),
    "linear": versioned("m3_oof_linear", "parquet"),
    "mlp_v0": versioned("m3_oof_mlp", "parquet"),
    "mlp_tuned": versioned("m3_oof_mlp_tuned", "parquet"),
    "mlp_tuned_clamp": versioned("m3_oof_mlp_tuned_clamp", "parquet"),
}
NF = RESULTS / "neuralfoil_v1.parquet"
NAMED = ["n0012.dat", "s9104.dat", "s9104BTE.dat", "fx62k153.dat", "goe531.dat", "goe440.dat"]


def load() -> tuple[pd.DataFrame, list[str]]:
    """One frame: the GBM OOF's rows and metadata, then <model>_<target>
    prediction columns for every model present."""
    base = pd.read_parquet(OOFS["gbm"])
    d = base.drop(columns=[f"{t}_pred" for t in TARGETS])
    for t in TARGETS:
        d[f"floor_{t}"] = base[f"{t}_floor"]
        d[f"gbm_{t}"] = base[f"{t}_pred"]
    models = ["floor", "gbm"]

    for name, path in list(OOFS.items())[1:]:
        if not path.exists():
            print(f"  (skipping {name}: {path} not found)")
            continue
        o = pd.read_parquet(path, columns=KEY + [f"{t}_pred" for t in TARGETS])
        o = o.rename(columns={f"{t}_pred": f"{name}_{t}" for t in TARGETS})
        n = len(d)
        d = d.merge(o, on=KEY, how="inner", validate="one_to_one")
        assert len(d) == n == len(o), f"{name}: rows differ from the GBM's ({n} vs {len(o)})"
        models.append(name)

    best_mlp = next((m for m in ("mlp_tuned_clamp", "mlp_tuned", "mlp_v0") if m in models), None)
    if best_mlp:
        for t in TARGETS:
            d[f"avg_{t}"] = (d[f"gbm_{t}"] + d[f"{best_mlp}_{t}"]) / 2
        models.append("avg")

    if NF.exists():
        nf = pd.read_parquet(NF, columns=KEY + ["nf_cl", "nf_cd", "nf_cm"])
        n = len(d)
        d = d.merge(nf, on=KEY, how="inner", validate="one_to_one")
        assert len(d) == n, f"NeuralFoil join lost rows: {n} -> {len(d)}"
        d["neuralfoil_cl"], d["neuralfoil_cm"] = d.pop("nf_cl"), d.pop("nf_cm")
        d["neuralfoil_log10_cd"] = np.log10(d.pop("nf_cd").clip(lower=1e-6))
        models.append("neuralfoil")
    else:
        print(f"  (skipping neuralfoil: {NF} not found)")
    # Read the table as a ladder: each rung knows more than the one above it.
    ladder = ["floor", "linear", "gbm", "mlp_v0", "mlp_tuned", "mlp_tuned_clamp",
              "avg", "neuralfoil"]
    return d, [m for m in ladder if m in models]


def label(m: str, models: list[str]) -> str:
    if m != "avg":
        return m
    best = next(x for x in ("mlp_tuned_clamp", "mlp_tuned", "mlp_v0") if x in models)
    return f"gbm+{best} /2"


def err(d: pd.DataFrame, m: str, t: str) -> pd.Series:
    """SIGNED error, original units; t may be 'cd'."""
    if t == "cd":
        return 10 ** d[f"{m}_log10_cd"] - 10 ** d["log10_cd"]
    return d[f"{m}_{t}"] - d[t]


def main() -> None:
    d, models = load()
    fmt = lambda x: f"{x:.4g}"                                       # noqa: E731
    pd.set_option("display.width", 220)
    md = [f"# M3: every model, identical rows (data {DATA_VERSION})\n",
          f"- commit: `{git_hash()}`",
          f"- rows: {len(d):,}, airfoils: {d['airfoil'].nunique():,}",
          "- gbm vs mlp_v0: untuned vs untuned. gbm vs mlp_tuned: untuned vs tuned.",
          "- neuralfoil is a reference, not a contest (trained on XFOIL, likely on these sections).\n"]

    # ---- headline -----------------------------------------------------------
    rows = []
    for m in models:
        r = {"model": label(m, models)}
        for t in ("cl", "cd", "cm", "log10_cd"):
            r[f"{t}_mae"] = err(d, m, t).abs().mean()
        for t in ("cl", "cd"):
            e = err(d, m, t).abs()
            r[f"{t}_p99"], r[f"{t}_max"] = e.quantile(0.99), e.max()
        rows.append(r)
    head = pd.DataFrame(rows).set_index("model")
    head.insert(1, "cl vs gbm", head["cl_mae"] / head.loc["gbm", "cl_mae"])
    print("HEADLINE (cd in original units)\n" + head.to_string(float_format=fmt))
    md += ["## Headline\n", "cd in original units. `cl vs gbm` = cl MAE ratio.\n",
           head.to_markdown(floatfmt=".4g"), ""]

    # ---- per fold, paired against the GBM -------------------------------------
    pf = pd.DataFrame({label(m, models): (err(d, m, "cl").abs() - err(d, "gbm", "cl").abs())
                       .groupby(d["fold"]).mean()
                       for m in models if m not in ("gbm", "floor")})
    print(f"\ncl per fold, model - gbm (negative = better than the GBM; bar {BAR})\n"
          + pf.to_string(float_format=lambda x: f"{x:+.4f}"))
    md += ["## cl per fold, paired against the GBM\n",
           f"Negative = better than the GBM. Bar {BAR}.\n",
           pf.to_markdown(floatfmt="+.4f"), ""]

    # ---- error correlation ------------------------------------------------------
    corr_models = [m for m in models if m not in ("floor", "avg")]
    for t in ("cl", "log10_cd"):
        c = pd.DataFrame({label(m, models): err(d, m, t) for m in corr_models}).corr()
        print(f"\nsigned-error correlation, {t}\n" + c.to_string(float_format=lambda x: f"{x:.3f}"))
        md += [f"## Signed-error correlation, {t}\n", c.to_markdown(floatfmt=".3f"), ""]

    # ---- splits -----------------------------------------------------------------
    splits = {
        "Re": d["re"],
        f"oscillating (cl_zigzag > {ZIGZAG_THRESHOLD})": d["cl_zigzag"] > ZIGZAG_THRESHOLD,
        "post_stall": d["post_stall"],
    }
    for name, key in splits.items():
        tab = pd.DataFrame({label(m, models): err(d, m, "cl").abs().groupby(key).mean()
                            for m in models})
        tab["n"] = key.value_counts().reindex(tab.index)
        print(f"\ncl MAE by {name}\n" + tab.to_string(float_format=fmt))
        md += [f"## cl MAE by {name}\n", tab.to_markdown(floatfmt=".4g"), ""]

    # ---- lift slope ---------------------------------------------------------------
    base = d[KEY + ["cl"]]
    slopes, truth = {}, None
    for m in [x for x in models if x not in ("floor", "avg")]:
        s = lift_curve_slopes(base.assign(cl_pred=d[f"{m}_cl"]))
        slopes[label(m, models)] = s.groupby("re")["slope_pred"].median()
        truth = s.groupby("re")["slope_true"].median()
    sl = pd.DataFrame({"truth": truth, **slopes})
    print("\nlift-curve slope, median by Re\n" + sl.to_string(float_format=lambda x: f"{x:.4f}"))
    md += ["## Lift-curve slope, median by Re\n", sl.to_markdown(floatfmt=".4f"), ""]

    # ---- named airfoils -------------------------------------------------------------
    named = [a for a in NAMED if a in set(d["airfoil"])]
    if named:
        sub = d[d["airfoil"].isin(named)]
        na = pd.DataFrame({label(m, models): err(sub, m, "cl").abs().groupby(sub["airfoil"]).mean()
                           for m in models if m != "floor"})
        cdmax = pd.DataFrame({f"max cd {label(m, models)}": (10 ** sub[f"{m}_log10_cd"])
                              .groupby(sub["airfoil"]).max()
                              for m in models if m.startswith("mlp")})
        na = na.join(cdmax).join((10 ** sub["log10_cd"]).groupby(sub["airfoil"]).max()
                                 .rename("max cd true"))
        print("\nnamed airfoils: cl MAE per model, and the largest cd each MLP predicts\n"
              + na.to_string(float_format=fmt))
        md += ["## Named airfoils\n", "cl MAE per model; largest predicted cd for each MLP.\n",
               na.to_markdown(floatfmt=".4g"), ""]

    out = versioned("m3_models", "md")
    out.write_text("\n".join(md))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()