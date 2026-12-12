"""Statistical analysis of the controlled synthetic study.

Unit of analysis: the replica (paired across methods and, for latent-sharing
conditions, across conditions). Bootstrap CIs resample whole replicas.
Outputs go to results/summaries/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
RAW = HERE / "results" / "raw"
SUM = HERE / "results" / "summaries"
B_BOOT = 10000
PROP = ["MFCM0", "RMFCM", "RMFCM_Upper", "Auto_RMFCM"]
COMP = ["FCM", "FCM_S", "FCM_D", "GK", "MFCM", "FCM_WD"]


def load(stage="main", block="confirm"):
    f = RAW / f"{stage}_{block}.csv"
    df = pd.read_csv(f, low_memory=False)
    df = df[df["method"] != "ALL"]
    man = {c["id"]: c for c in json.loads((HERE / "config" / "design.json").read_text(encoding="utf-8"))}
    # conditions declared duplicates reuse the results of their original
    extra = []
    for cid, c in man.items():
        if c["duplicate_of"] and c["duplicate_of"] in set(df["cond"]):
            d = df[df["cond"] == c["duplicate_of"]].copy()
            d["cond"] = cid
            d["family"] = c["family"]
            extra.append(d)
    if extra:
        df = pd.concat([df] + extra, ignore_index=True)
    return df, man


def boot_ci(x, rng, B=B_BOOT, stat=np.mean):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return np.nan, np.nan
    idx = rng.integers(0, x.size, size=(B, x.size))
    s = stat(x[idx], axis=1)
    return float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975))


def paired_test(d):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    nz = d[np.abs(d) > 1e-12]
    if nz.size == 0:
        return 1.0, "all_ties"
    if (d.size - nz.size) / d.size > 0.5:
        k = int((nz > 0).sum())
        return float(stats.binomtest(k, nz.size, 0.5).pvalue), "sign"
    try:
        return float(stats.wilcoxon(nz).pvalue), "wilcoxon"
    except ValueError:
        return np.nan, "na"


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    idx = np.argsort(p[ok])
    pv = p[ok][idx]
    adj = np.maximum.accumulate(np.minimum(1.0, (len(pv) - np.arange(len(pv))) * pv))
    tmp = np.empty_like(pv)
    tmp[idx] = adj
    out[ok] = tmp
    return out


def describe(d, rng):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    lo, hi = boot_ci(d, rng)
    sd = d.std(ddof=1) if d.size > 1 else np.nan
    p, test = paired_test(d)
    return {"n": d.size, "mean": d.mean() if d.size else np.nan, "median": np.median(d) if d.size else np.nan,
            "ci_lo": lo, "ci_hi": hi, "mcse": sd / np.sqrt(d.size) if d.size > 1 else np.nan,
            "effect_dz": d.mean() / sd if sd and sd > 0 else np.nan,
            "wins": float(np.mean(d > 1e-12)), "losses": float(np.mean(d < -1e-12)), "p": p, "test": test}


def wide(df, metric="ARI"):
    return df.pivot_table(index=["cond", "rep"], columns="method", values=metric, aggfunc="first")


def condition_table(df, metric="ARI", rng=None):
    rng = rng or np.random.default_rng(1)
    rows = []
    for (cond, meth), g in df.groupby(["cond", "method"]):
        x = g[metric].astype(float).values
        lo, hi = boot_ci(x, rng, B=2000)
        rows.append({"cond": cond, "method": meth, "n": int(np.isfinite(x).sum()), "mean": np.nanmean(x),
                     "sd": np.nanstd(x, ddof=1), "ci_lo": lo, "ci_hi": hi,
                     "fail": int((g["status"] != "ok").sum())})
    return pd.DataFrame(rows)


def contrast_within(W, cond, a, b):
    """ARI(a) - ARI(b) per replica in one condition."""
    s = W.loc[cond]
    return (s[a] - s[b]).values


def contrast_between(W, cond1, cond0, a, b):
    """(Y_cond1 - Y_cond0) with Y = a - b, paired by replica (shared latent noise)."""
    y1 = (W.loc[cond1][a] - W.loc[cond1][b])
    y0 = (W.loc[cond0][a] - W.loc[cond0][b])
    j = y1.index.intersection(y0.index)
    return (y1.loc[j] - y0.loc[j]).values


def primary_hypotheses(df, rng):
    W = wide(df)
    out = []
    pairs = {"H1": ("C01", "C00"), "H2": ("C02", "C01"), "H3": ("C03", "C01"), "H4a": ("C04", "C01"),
             "H4b": ("C05", "C03"), "H6a": ("C06", "C01"), "H6b": ("C07", "C03")}
    for meth in ["Auto_RMFCM", "RMFCM"]:
        for h, (c1, c0) in pairs.items():
            d = contrast_between(W, c1, c0, meth, "MFCM0")
            out.append({"hyp": h, "method": meth, "contrast": f"Y_{c1}-Y_{c0} (Y={meth}-MFCM0)", **describe(d, rng)})
        y = lambda c: (W.loc[c][meth] - W.loc[c]["MFCM0"])
        idx = y("C05").index
        d = ((y("C05") - y("C03")) - (y("C04") - y("C01"))).loc[idx].values
        out.append({"hyp": "H5", "method": meth, "contrast": "(Y05-Y03)-(Y04-Y01)", **describe(d, rng)})
    # H7: Auto vs Upper within each motivating condition, replicas with non-empty J+
    nonempty = df[(df["method"] == "Auto_RMFCM") & (df["nJplus"] > 0)][["cond", "rep"]]
    keep = set(map(tuple, nonempty.values))
    for cond in sorted(set(c for c, _ in W.index) & {f"C{i:02d}" for i in range(16)} | {"C14a"}):
        if cond not in W.index.get_level_values(0):
            continue
        s = W.loc[cond]
        s = s[[(cond, r) in keep for r in s.index]]
        d = (s["Auto_RMFCM"] - s["RMFCM_Upper"]).values
        out.append({"hyp": "H7", "method": "Auto_RMFCM", "contrast": f"{cond}: Auto - Upper", **describe(d, rng)})
    res = pd.DataFrame(out)
    res["p_holm"] = np.nan
    for meth in res["method"].unique():
        mask = (res["method"] == meth) & res["hyp"].str.match(r"H[1-6]")
        res.loc[mask, "p_holm"] = holm(res.loc[mask, "p"].values)
    mask = res["hyp"] == "H7"
    res.loc[mask, "p_holm"] = holm(res.loc[mask, "p"].values)
    return res


def ablation(df, rng, conds=None):
    W = wide(df)
    rows = []
    for cond in sorted(set(W.index.get_level_values(0))):
        if conds and cond not in conds:
            continue
        s = W.loc[cond]
        for meth in ["RMFCM", "Auto_RMFCM", "RMFCM_Upper"]:
            for name, d in [("reg (vs MFCM0)", s[meth] - s["MFCM0"]), ("local (vs FCM)", s[meth] - s["FCM"]),
                            ("integration (vs max)", s[meth] - np.maximum(s["FCM"], s["MFCM0"]))]:
                rows.append({"cond": cond, "method": meth, "delta": name, **describe(d.values, rng)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    block = sys.argv[1] if len(sys.argv) > 1 else "confirm"
    SUM.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261211)
    df, man = load("main", block)
    condition_table(df, "ARI", rng).to_csv(SUM / f"cond_ARI_{block}.csv", index=False)
    if {"C00", "C05"} <= set(df["cond"]):
        primary_hypotheses(df, rng).to_csv(SUM / f"primary_{block}.csv", index=False)
    print("written", SUM)
