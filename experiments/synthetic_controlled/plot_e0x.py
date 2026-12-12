"""Figures for E02 (rotation / within-group correlation) and the exploratory E09 family
(S1/S2 mechanism: one-factor sweeps, 2^5 cause factorial, beta curves). Each figure states
the number of replicas. E09 is exploratory (seed block 'explore')."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from plot_results import COLORS, save  # noqa: E402

RAW = HERE / "results" / "raw"
SUM = HERE / "results" / "summaries"
COMP = ["FCM", "FCM_S", "FCM_D", "GK", "MFCM", "FCM_WD"]
LINE = ["FCM", "FCM_S", "FCM_D", "GK", "FCM_WD", "MFCM0", "RMFCM", "Auto_RMFCM"]


def ci(s):
    return 1.96 * s.std() / np.sqrt(s.count())


def fig_e02():
    d = pd.read_csv(RAW / "main_confirm.csv", low_memory=False, usecols=["cond", "rep", "method", "ARI"])
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
    for ax, base in zip(axes[:2], ["C01", "C03"]):
        s = d[d["cond"].str.startswith(f"E02_rot_{base}_t")].copy()
        s["theta"] = s["cond"].str.extract(r"_t(\d+)$")[0].astype(int)
        for meth in LINE:
            g = s[s["method"] == meth].groupby("theta")["ARI"]
            ax.errorbar(g.mean().index, g.mean(), yerr=g.apply(ci), color=COLORS[meth], lw=1, ms=2, marker="o",
                        label=meth.replace("_", "-"))
        ax.set_xlabel("rotation angle (degrees)"); ax.set_title(f"{base} rotated", fontsize=8)
        ax.set_xticks([0, 15, 30, 45, 60, 75, 90])
    axes[0].set_ylabel("ARI"); axes[0].set_ylim(-0.05, 1.05)
    ax = axes[2]
    ids = ["E02_corr_0_0", "E02_corr_0.5_0.5", "E02_corr_0.9_0.9", "E02_corr_0.9_0", "E02_corr_0.9_-0.9"]
    labs = ["0 / 0", ".5 / .5", ".9 / .9", ".9 / 0", ".9 / -.9"]
    w = 0.1
    for k, meth in enumerate(LINE):
        g = d[(d["method"] == meth) & d["cond"].isin(ids)].groupby("cond")["ARI"]
        m, e = g.mean().reindex(ids), g.apply(ci).reindex(ids)
        ax.bar(np.arange(len(ids)) + (k - len(LINE) / 2) * w, m, w, yerr=e, color=COLORS[meth], error_kw={"lw": 0.4})
    ax.set_xticks(range(len(ids))); ax.set_xticklabels(labs, fontsize=6)
    ax.set_xlabel("correlation (group 1 / group 2)")
    axes[0].legend(fontsize=5, ncol=2)
    fig.suptitle("E02: rotation and within-group correlation (B = 100, 95% CI)", fontsize=8)
    fig.tight_layout()
    save(fig, "fig12_e02_rotation_correlation")


def load_explore():
    fs = [RAW / "main_explore.csv", RAW / "main_explore_F.csv"]
    d = pd.concat([pd.read_csv(f, low_memory=False, usecols=["cond", "rep", "method", "ARI"]) for f in fs if f.exists()])
    W = d.pivot_table(index=["cond", "rep"], columns="method", values="ARI", aggfunc="first")
    W["best_comp"] = W[[c for c in COMP if c in W]].max(axis=1)
    return W.reset_index()


def fig_e09_factorial(W):
    f = W[W["cond"].str.startswith("E09F_")].copy()
    p = f["cond"].str.extract(r"pm([\d.]+)_n(\d+)_sy([\d.]+)_k([\d.]+)_sx([\d.]+)").astype(float)
    p.columns = ["pm", "n", "sy", "k", "sx"]
    f = pd.concat([f, p], axis=1)
    f["D"] = f["Auto_RMFCM"] - f["best_comp"]
    g = f.groupby(["pm", "n", "sy", "k", "sx"])
    m = g[["Auto_RMFCM", "best_comp", "MFCM0", "D"]].mean()
    e = g["D"].apply(ci)
    m = m.sort_values("D", ascending=False)
    e = e.reindex(m.index)
    labs = [f"pm {a:g} | n {int(b)} | sy {c:g} | k {d:g} | sx {x:g}" for a, b, c, d, x in m.index]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 5.2), sharey=True, gridspec_kw={"width_ratios": [1.3, 1]})
    y = np.arange(len(m))
    ax = axes[0]
    ax.barh(y + 0.27, m["Auto_RMFCM"], 0.27, color=COLORS["Auto_RMFCM"], label="Auto-RMFCM")
    ax.barh(y, m["best_comp"], 0.27, color="0.55", label="best of 6 competitors (per replica)")
    ax.barh(y - 0.27, m["MFCM0"], 0.27, color="#9ecae1", label="MFCM0 (lambda = 0)")
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=5.5); ax.invert_yaxis()
    ax.set_xlabel("ARI (mean)"); ax.set_xlim(0, 1); ax.legend(fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, frameon=False)
    ax = axes[1]
    col = ["#1a7f37" if (mm - ee) > 0 else ("#c62828" if (mm + ee) < 0 else "0.6") for mm, ee in zip(m["D"], e)]
    ax.barh(y, m["D"], xerr=e, color=col, error_kw={"lw": 0.5})
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("Auto - best competitor\n(95% CI)")
    fig.suptitle("E09 cause factorial 2^5 (exploratory, B = 100 per cell). Green: Auto significantly better; red: worse.\n"
                 "pm = minority proportion, sy/sx = separation in Y/X (sd of group 1), k = Y-variance ratio group2/group1",
                 fontsize=7)
    fig.tight_layout()
    save(fig, "fig13_e09_cause_factorial")


def fig_e09_sweeps(W):
    s1 = "E09_S1"
    sweeps = [("minority proportion pm", {"E09_pm0.05": 0.05, s1: 0.09, "E09_pm0.15": 0.15, "E09_pm0.25": 0.25, "E09_pm0.5": 0.5}, False),
              ("sample size n", {s1: 200, "E09_n500": 500, "E09_n1000": 1000}, False),
              ("X/Y variance ratio a (group 1)", {"E09_a35": 35, "E09_a100": 100, s1: 400, "E09_a1600": 1600}, True),
              ("Y-variance ratio group2/group1", {"E09_v2y0.25": 0.25, "E09_v2y1": 1, s1: 4, "E09_v2y16": 16}, True),
              ("Y separation sy", {"E09_sy2": 2, "E09_sy3.5": 3.5, s1: 5.37, "E09_sy8": 8}, False),
              ("X separation sx", {"E09_sx0": 0, s1: 1.9, "E09_sx4": 4}, False)]
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.0))
    for ax, (lab, mp, logx) in zip(axes.flat, sweeps):
        d = W[W["cond"].isin(mp)].copy()
        d["x"] = d["cond"].map(mp)
        for meth, colr, ls in [("Auto_RMFCM", COLORS["Auto_RMFCM"], "-"), ("best_comp", "0.4", "--"), ("MFCM0", COLORS["MFCM0"], ":")]:
            g = d.groupby("x")[meth]
            ax.errorbar(g.mean().index, g.mean(), yerr=g.apply(ci), color=colr, ls=ls, lw=1, ms=2.5, marker="o")
        ax.axvline(mp[s1], color="k", lw=0.4, alpha=0.4)
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(lab, fontsize=6.5); ax.set_ylim(-0.05, 1.05); ax.tick_params(labelsize=6)
    # interventions on S1: standardization, irrelevant columns
    ax = axes.flat[6]
    ids, labs = ["E09_S1", "E09_S1_standard", "E09_S1_extra_irr", "E09_S2"], ["S1", "S1\nz-score", "S1 + 2\nirrel.", "S2"]
    for k, (meth, colr) in enumerate([("Auto_RMFCM", COLORS["Auto_RMFCM"]), ("best_comp", "0.55"), ("MFCM0", COLORS["MFCM0"])]):
        g = W[W["cond"].isin(ids)].groupby("cond")[meth]
        ax.bar(np.arange(4) + (k - 1) * 0.27, g.mean().reindex(ids), 0.27, yerr=g.apply(ci).reindex(ids), color=colr,
               error_kw={"lw": 0.4})
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=6); ax.set_ylim(-0.05, 1.05); ax.tick_params(labelsize=6)
    ax = axes.flat[7]
    ax.axis("off")
    ax.plot([], [], color=COLORS["Auto_RMFCM"], label="Auto-RMFCM")
    ax.plot([], [], color="0.4", ls="--", label="best of 6 competitors\n(per replica)")
    ax.plot([], [], color=COLORS["MFCM0"], ls=":", label="MFCM0 (lambda = 0)")
    ax.legend(fontsize=6.5, loc="center", frameon=False)
    for a in axes[:, 0]:
        a.set_ylabel("ARI", fontsize=7)
    fig.suptitle("E09: one factor at a time around S1 (vertical line), exploratory, B = 100, 95% CI", fontsize=8)
    fig.tight_layout()
    save(fig, "fig14_e09_sweeps")


def fig_e09_beta():
    g = pd.read_csv(RAW / "grid_explore.csv", low_memory=False, usecols=["cond", "rep", "method", "beta", "ARI", "XB", "H"])
    g = g[g["method"].str.startswith("GRID_")]
    ids = ["E09_S1", "E09_S2", "E09_pm0.5", "E09_sx0", "E09_S1_standard", "E09_a35"]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.0), sharey=True)
    for ax, cid in zip(axes.flat, ids):
        s = g[g["cond"] == cid]
        c = s.groupby("beta")["ARI"].agg(["mean", "std", "count"])
        pos = c[c.index > 0]
        ax.plot(pos.index, pos["mean"], "-o", ms=2, lw=1, color=COLORS["RMFCM"])
        ax.fill_between(pos.index, pos["mean"] - 1.96 * pos["std"] / np.sqrt(pos["count"]),
                        pos["mean"] + 1.96 * pos["std"] / np.sqrt(pos["count"]), color=COLORS["RMFCM"], alpha=0.2)
        if 0 in c.index:
            ax.axhline(c.loc[0, "mean"], color=COLORS["MFCM0"], ls="--", lw=0.8)
        H = s.groupby("rep")["H"].first()
        ax.axvline(H.median(), color=COLORS["Auto_RMFCM"], lw=1.2, label="Auto: beta = H (median)")
        Wx = s.pivot_table(index="rep", columns="beta", values="XB", aggfunc="first")
        bx = Wx.idxmin(axis=1)
        ax.axvline(bx.median(), color="#c62828", lw=1.0, ls="-.", label="Xie-Beni choice (median)")
        ax.set_xscale("log"); ax.set_title(cid.replace("E09_", ""), fontsize=8); ax.set_ylim(-0.05, 1.05)
        ax.tick_params(labelsize=6); ax.set_xlabel(r"$\beta=\lambda p^m$", fontsize=7)
    axes[0, 0].set_ylabel("ARI"); axes[1, 0].set_ylabel("ARI")
    axes[0, 0].legend(fontsize=5.5, loc="upper left")
    fig.suptitle("E09: ARI vs beta (exploratory, B = 100); dashed: beta = 0 (MFCM0)", fontsize=8)
    fig.tight_layout()
    save(fig, "fig15_e09_beta")


def fig_e09_partitions():
    """Illustration: one replica of S1 and S2 (the one whose Auto ARI is closest to the
    condition median), true groups vs Auto-RMFCM, MFCM0 and the best competitor of that replica.
    Recomputed with the same samples, initializations and selection rule as run_experiments."""
    import json
    import core
    import generators as gen
    import run_experiments as rx
    from sklearn.metrics import adjusted_rand_score as ari
    man = {c["id"]: c for c in json.loads((HERE / "config" / "design.json").read_text(encoding="utf-8"))}
    d = pd.read_csv(RAW / "main_explore.csv", low_memory=False, usecols=["cond", "rep", "method", "ARI"])
    ids = ["E09_S1", "E09_S2", "E09F_pm0.5_n200_sy5.37_k4_sx1.9"]
    titles = ["S1 (minority 9%)", "S2", "S1 geometry, balanced groups"]
    fig, axes = plt.subplots(len(ids), 4, figsize=(7.2, 1.95 * len(ids)))
    for row, (cid, tt) in enumerate(zip(ids, titles)):
        dd = d if cid in set(d["cond"]) else pd.read_csv(RAW / "main_explore_F.csv", low_memory=False,
                                                          usecols=["cond", "rep", "method", "ARI"])
        a = dd[(dd["cond"] == cid) & (dd["method"] == "Auto_RMFCM")].set_index("rep")["ARI"]
        rep = int((a - a.median()).abs().idxmin())
        W = dd[(dd["cond"] == cid) & (dd["rep"] == rep)].set_index("method")["ARI"]
        comp = W[[c for c in COMP if c in W]].idxmax()
        cond = man[cid]
        s = gen.sample(cond, "explore", rep)
        X, y = core.drop_constant(s["X"])[0], s["y"]
        m = float(cond["m"]); n, c = X.shape[0], int(cond["c"])
        inits = rx.init_sets("explore", rep, n, c, 100)
        cal = core.calibrate(X, m)
        parts = {"true groups": y}
        for name, lam in [("Auto-RMFCM", cal["lam"]), ("MFCM0 (lambda=0)", 0.0)]:
            best = min((core.run_rmfcm(X, ctr, m, lam) for ctr in inits), key=lambda r: r["J"])
            parts[name] = best["labels"]
        best = None
        for k, ctr in enumerate(inits):
            np.random.seed(gen.seed_of("nprand", "explore", rep, k) % (2 ** 32))
            with np.errstate(all="ignore"):
                res = rx.run_method(comp, X, ctr, m)
            Z = np.asarray(res[2], float)
            if np.isfinite(res[0]) and np.all(np.isfinite(Z)) and (best is None or res[0] < best[0]):
                best = (float(res[0]), Z)
        parts[f"{comp.replace('_', '-')} (best competitor)"] = best[1].argmax(axis=1)
        for k, (lab, z) in enumerate(parts.items()):
            ax = axes[row, k]
            # colour by the true-minority overlap so colours are comparable across panels
            zz = np.asarray(z)
            if k > 0:
                cnt = [np.mean(y[zz == g] == 1) if np.any(zz == g) else 0 for g in range(c)]
                zz = (zz == int(np.argmax(cnt))).astype(int)
            ax.scatter(X[:, 0], X[:, 1], c=np.where(zz == 1, "#c62828", "#7a9cc6"), s=3, lw=0)
            sub = "" if k == 0 else f"ARI = {ari(y, z):.2f}"
            ax.set_title(f"{lab}\n{sub}" if k else f"{tt}, replica {rep}\n{lab}", fontsize=6.5)
            ax.tick_params(labelsize=5)
            if k == 0:
                ax.set_ylabel("Y (low variance)", fontsize=6)
            if row == len(ids) - 1:
                ax.set_xlabel("X (high variance)", fontsize=6)
    fig.suptitle("E09: partitions on a typical replica (red = group matched to the true minority)", fontsize=8)
    fig.tight_layout()
    save(fig, "fig16_e09_partitions")


if __name__ == "__main__":
    if "partitions" in sys.argv:
        fig_e09_partitions(); sys.exit()
    fig_e02()
    W = load_explore()
    fig_e09_factorial(W)
    fig_e09_sweeps(W)
    fig_e09_beta()
    print("done")
