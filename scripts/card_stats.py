"""
The numbers in the data card, computed from the files -- for any manifest.

M3 week 2 (24 Sep), written for the v2 card. Every statistic in DATA_CARD.md
§6, and the numeric claims in §7.2-7.4, recomputed from the rows, meta and QC
files restricted to a manifest's airfoils.

RUN IT ON v1 FIRST. The `card v1` column holds the numbers the published v1
card states; the `v1` column must reproduce them before the `v2` column is
trusted. Where a published number does not reproduce, the card's definition
differs from the one here -- fix the definition, not the card.

Truncated peak is printed two ways because the card does not state its
denominator; on the committed files both reproduce the published v1 row.

KNOWN, 24 Sep: v1's §7.3-7.4 figures (zigzag medians, 1e5 slope and R^2, the
357 / 1-of-1,554 counts) do NOT reproduce from the committed QC file under any
sweep filter tried (n_converged >= 1, 3, 5, 10, 20; slope_n_fit >= 5, 10) --
most likely they came from an earlier QC run during development. Every
qualitative claim holds; the v2 card reports these recomputed values. §6 and
§8's 0.148 (the 1e7 99th percentile) do reproduce.

    uv run scripts/card_stats.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from make_folds import read_manifest

ROWS = Path("data/processed/m2_polars_v1.csv")
META = Path("data/processed/m2_polars_v1_meta.csv")
QC = Path("data/processed/qc_m2_polars_v1.csv")
AUDIT = Path("data/processed/uiuc_audit.csv")
MANIFESTS = {"v1": Path("configs/airfoils_m2.txt"), "v2": Path("configs/airfoils_m2_v2.txt")}

RES = [1e5, 3e5, 1e6, 3e6, 1e7]
RE_LABEL = {1e5: "1e5", 3e5: "3e5", 1e6: "1e6", 3e6: "3e6", 1e7: "1e7"}
TC_BANDS = [0, 0.06, 0.09, 0.12, 0.15, 0.20]

# What DATA_CARD.md v1 publishes, for the reproduction check.
CARD_V1 = {
    "airfoils": 1628, "rows": 333740, "converged rows": 295653, "convergence %": 88.6,
    "sweeps": 8140, "hangs": 346, "hang %": 4.25, "airfoils hanging >= once": 269,
    "retry attempts": 14938, "retry recovered": 8039, "retry recovered %": 53.8,
    "retry attempts / sweep": 1.84,
    **{f"{RE_LABEL[r]} mean sweep conv %": v for r, v in zip(RES, (87.2, 85.4, 88.1, 91.6, 90.8))},
    **{f"{RE_LABEL[r]} sweeps < 3 pts": v for r, v in zip(RES, (17, 36, 43, 39, 31))},
    **{f"{RE_LABEL[r]} hangs": v for r, v in zip(RES, (67, 137, 78, 41, 23))},
    **{f"{RE_LABEL[r]} truncated peak %": v for r, v in zip(RES, (20.0, 38.3, 50.3, 75.8, 92.7))},
    **{f"{RE_LABEL[r]} median cl_zigzag": v for r, v in zip(RES, (0.253, 0.105, 0.065, 0.045, 0.030))},
    "1e7 cl_zigzag p99": 0.148,
    "1e5 median slope": 0.1250, "1e5 median slope_r2": 0.963, "1e6 median slope_r2": 0.999,
    "negative slopes": 10, "negative slopes at 1e5": 10,
    "smooth at 1e7, sawtooth at 1e5": 357, "sawtooth at 1e7": 1, "zigzag defined at 1e7": 1554,
    **{f"t/c {b} sweeps": v for b, v in zip(("<=6%", "6-9%", "9-12%", "12-15%", "15-20%"),
                                             (355, 1835, 2265, 1895, 1455))},
    **{f"t/c {b} hangs": v for b, v in zip(("<=6%", "6-9%", "9-12%", "12-15%", "15-20%"),
                                            (40, 198, 72, 29, 5))},
}


def stats(names: set[str], rows, meta, qc, audit) -> dict:
    r = rows[rows["airfoil"].isin(names)]
    q = qc[qc["airfoil"].isin(names)]
    m = meta[meta["airfoil"].isin(names)]
    to = q["timed_out"].astype(bool)
    s = {
        "airfoils": r["airfoil"].nunique(), "rows": len(r),
        "converged rows": int(r["converged"].sum()),
        "convergence %": 100 * r["converged"].mean(),
        "sweeps": len(q), "hangs": int(to.sum()), "hang %": 100 * to.mean(),
        "airfoils hanging >= once": int(to.groupby(q["airfoil"]).any().sum()),
        "retry attempts": int(m["n_retry_attempted"].sum()),
        "retry recovered": int(m["n_retry_recovered"].sum()),
    }
    s["retry recovered %"] = 100 * s["retry recovered"] / s["retry attempts"]
    s["retry attempts / sweep"] = s["retry attempts"] / s["sweeps"]

    for re in RES:
        g, lab = q[q["re"] == re], RE_LABEL[re]
        trunc = g["a_clmax"] == g["a_max_conv"]
        s[f"{lab} mean sweep conv %"] = 100 * g["conv_frac"].mean()
        s[f"{lab} sweeps < 3 pts"] = int((g["n_converged"] < 3).sum())
        s[f"{lab} hangs"] = int(g["timed_out"].astype(bool).sum())
        s[f"{lab} truncated peak %"] = 100 * trunc[g["a_clmax"].notna()].mean()
        s[f"{lab} truncated peak % (n_conv>=3)"] = 100 * trunc[g["n_converged"] >= 3].mean()
        s[f"{lab} median cl_zigzag"] = g["cl_zigzag"].median()
        s[f"{lab} median slope"] = g["slope_linear"].median()
        s[f"{lab} median slope_r2"] = g["slope_r2"].median()

    neg = q["slope_linear"] < 0
    s["negative slopes"] = int(neg.sum())
    s["negative slopes at 1e5"] = int((neg & (q["re"] == 1e5)).sum())

    # §8's "high-Re 99th percentile" is at 1e7: 0.1478 on v1's files, the card's
    # 0.148 (checked 24 Sep; Re >= 3e6 gives 0.172 and does not match).
    s["1e7 cl_zigzag p99"] = q.loc[q["re"] == 1e7, "cl_zigzag"].quantile(0.99)

    z = q.pivot_table(index="airfoil", columns="re", values="cl_zigzag")
    both = z[[1e5, 1e7]].dropna()
    s["smooth at 1e7, sawtooth at 1e5"] = int(((both[1e7] < 0.05) & (both[1e5] > 0.3)).sum())
    s["zigzag defined at 1e7"] = int(z[1e7].notna().sum())
    s["sawtooth at 1e7"] = int((z[1e7] > 0.3).sum())

    tc = q.merge(audit[["filename", "max_thickness"]], left_on="airfoil",
                 right_on="filename", how="left")
    band = pd.cut(tc["max_thickness"], TC_BANDS)
    for (iv, lab) in zip(band.cat.categories, ("<=6%", "6-9%", "9-12%", "12-15%", "15-20%")):
        sel = band == iv
        s[f"t/c {lab} sweeps"] = int(sel.sum())
        s[f"t/c {lab} hangs"] = int(tc.loc[sel, "timed_out"].astype(bool).sum())
    return s


def main() -> None:
    rows = pd.read_csv(ROWS, usecols=["airfoil", "re", "alpha", "converged"])
    meta = pd.read_csv(META)
    qc = pd.read_csv(QC)
    audit = pd.read_csv(AUDIT)

    cols = {v: stats(set(read_manifest(p)), rows, meta, qc, audit)
            for v, p in MANIFESTS.items() if p.exists()}
    t = pd.DataFrame(cols)
    t.insert(0, "card v1", pd.Series(CARD_V1))
    t["v2 - v1"] = t["v2"] - t["v1"] if "v2" in t else np.nan

    def ok(row) -> str:
        pub, got = row["card v1"], row["v1"]
        if pd.isna(pub):
            return ""
        tol = 0.051 if abs(pub) >= 1 and pub != int(pub) else 0.0006 if abs(pub) < 1 else 0.5
        return "ok" if abs(got - pub) <= tol else "DIFFERS"
    t["v1 reproduces card"] = t.apply(ok, axis=1)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 200)
    def fmt(x: float) -> str:
        if pd.isna(x):
            return ""
        return f"{x:,.0f}" if float(x).is_integer() else f"{x:,.4g}"
    print(t.to_string(formatters={c: fmt for c in t.columns if c != "v1 reproduces card"}))
    n_bad = (t["v1 reproduces card"] == "DIFFERS").sum()
    print(f"\n{n_bad} published v1 number(s) not reproduced"
          + (" -- read those rows before trusting v2" if n_bad else ""))


if __name__ == "__main__":
    main()
