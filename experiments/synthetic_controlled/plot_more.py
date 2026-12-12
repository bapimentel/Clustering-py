"""Result figures (require the confirmatory CSVs): paired contrasts of the motivating
scenarios, factorial regime maps, sweeps, ablation, beta sensitivity, regret,
E08 diagnostics, fixed-prototype gamma/G, dimensionality, dependence, preprocessing,
cost. Each figure states the number of replicas."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402
from plot_results import COLORS, ORDER, save  # noqa: E402

SUM = HERE / "results" / "summaries"
RAW = HERE / "results" / "raw"
SHOW = ["FCM", "FCM_S", "FCM_D", "GK", "FCM_WD", "MFCM0", "RMFCM", "RMFCM_Upper", "Auto_RMFCM"]


def fig_motivating_ari(df):
    ids = ["C00", "C01", "C02", "C03", "C04", "C05", "C06", "C07", "C08", "C09", "C10", "C11", "C12", "C13", "C14", "C14a", "C15"]
    t = df[df["cond"].isin(ids)].groupby(["cond", "method"])["ARI"].agg(["mean", "std", "count"]).reset_index()
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    w = 0.09
    for k, meth in enumerate(SHOW):
        s = t[t["method"] == meth].set_index("cond").reindex(ids)
        x = np.arange(len(ids)) + (k - len(SHOW) / 2) * w
        ax.bar(x, s["mean"], w, color=COLORS[meth], label=meth.replace("_", "-"),
               yerr=1.96 * s["std"] / np.sqrt(s["count"]), error_kw={"lw": 0.4})
    ax.set_xticks(range(len(ids))); ax.set_xticklabels(ids)
    ax.set_ylabel("ARI (mean, 95% CI)"); ax.axhline(0, color="k", lw=0.5)
    n = int(t["count"].max())
    ax.set_title(f"Motivating scenarios: absolute ARI per method (B = {n} replicas, R = 100 initializations)")
    ax.legend(ncol=9, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    save(fig, "fig02_motivating_ari")


def fig_primary(prim):
    p = prim[prim["hyp"] != "H7"]
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    labs = []
    for k, (_, r) in enumerate(p.iterrows()):
        c = COLORS[r["method"]]
        ax.errorbar(r["mean"], k, xerr=[[r["mean"] - r["ci_lo"]], [r["ci_hi"] - r["mean"]]], fmt="o", color=c, ms=3, lw=0.8)
        labs.append(f"{r['hyp']} {r['method'].replace('_RMFCM','').replace('_','-')}: {r['contrast'].split(' (')[0]}")
    ax.axvline(0, color="k", lw=0.5)
    ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs, fontsize=6)
    ax.set_xlabel("paired difference of Y = ARI(method) - ARI(MFCM0) between conditions (95% bootstrap CI)")
    ax.invert_yaxis()
    save(fig, "fig03_primary_contrasts")


def fig_factorial(cells):
    q = cells[cells["quantity"].isin(["ARI_Auto_RMFCM", "Auto_RMFCM-MFCM0", "Auto_RMFCM-FCM", "Auto_RMFCM-GK"])]
    geoms = ["iso", "common", "hetero", "inverted"]
    fig, axes = plt.subplots(4, 3, figsize=(7.2, 8.0))
    for r, quant in enumerate(["ARI_Auto_RMFCM", "Auto_RMFCM-MFCM0", "Auto_RMFCM-FCM", "Auto_RMFCM-GK"]):
        for cidx, D in enumerate([1.0, 3.0, 6.0]):
            ax = axes[r, cidx]
            s = q[(q["quantity"] == quant) & (q["D"] == D)]
            rows, labels = [], []
            for g in geoms:
                for a in ([1.0] if g == "iso" else [10.0, 40.0, 400.0]):
                    for d in (["Y"] if g == "iso" else ["X", "Y"]):
                        v = [s[(s["geometry"] == g) & (s["a"] == a) & (s["dir"] == d) & (s["pmin"] == pm)]["mean"].mean()
                             for pm in [0.1, 0.25, 0.5]]
                        rows.append(v); labels.append(f"{g[:3]} a{a:g} {d}")
            M = np.array(rows)
            if quant.startswith("ARI"):
                im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1, aspect="auto")
            else:
                im = ax.imshow(M, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
            ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["0.10", "0.25", "0.50"])
            ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels if cidx == 0 else [], fontsize=5)
            if r == 0:
                ax.set_title(f"D = {D:g}")
            if cidx == 2:
                cb = fig.colorbar(im, ax=ax, fraction=0.05); cb.ax.tick_params(labelsize=6)
                cb.set_label(quant.replace("_RMFCM", "").replace("_", " "), fontsize=6)
            if r == 3:
                ax.set_xlabel("minority proportion")
    fig.suptitle("Factorial regime map (B = 100 per cell): Auto-RMFCM absolute ARI and paired differences", fontsize=8)
    fig.tight_layout()
    save(fig, "fig04_factorial_maps")


def fig_sweeps(df):
    fams = [("E01_aniso_common_a", "a", "common anisotropy a"), ("E01_aniso_inv_a", "a", "inverted anisotropy a"),
            ("E01_imb_C01_p", "p", "minority proportion (C01)"), ("E01_imb_C03_p", "p", "minority proportion (C03)"),
            ("E01_sep_C01_D", "D", "separation D (C01)"), ("E01_sep_C03_D", "D", "separation D (C03)")]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4))
    for ax, (pre, key, lab) in zip(axes.flat, fams):
        d = df[df["cond"].str.startswith(pre) & ~df["cond"].str.contains("n5000")].copy()
        if d.empty:
            ax.set_visible(False); continue
        d["x"] = d["cond"].str.replace(pre, "", regex=False).astype(float)
        for meth in ["FCM", "FCM_S", "FCM_D", "GK", "MFCM0", "RMFCM", "Auto_RMFCM"]:
            s = d[d["method"] == meth].groupby("x")["ARI"].agg(["mean", "std", "count"])
            ax.errorbar(s.index, s["mean"], yerr=1.96 * s["std"] / np.sqrt(s["count"]), color=COLORS[meth], lw=1,
                        ms=2, marker="o", label=meth.replace("_", "-"))
        if key == "a":
            ax.set_xscale("log")
        ax.set_xlabel(lab); ax.set_ylabel("ARI"); ax.set_ylim(-0.05, 1.05)
    axes.flat[0].legend(fontsize=5.5, ncol=2)
    fig.suptitle("Univariate sweeps (E01), B = 100 per point, 95% CI", fontsize=8)
    fig.tight_layout()
    save(fig, "fig05_sweeps")


def fig_beta():
    f = SUM / "grid_beta_curves.csv"
    if not f.exists():
        return
    c = pd.read_csv(f)
    mainf = pd.read_csv(RAW / "main_confirm.csv", low_memory=False)
    H = mainf[mainf["method"] == "Auto_RMFCM"].groupby("cond")["H"].apply(list)
    ids = [i for i in ["C00", "C01", "C02", "C03", "C04", "C05", "C06", "C07", "C08", "C09", "C10", "C11", "C12", "C13", "C14", "C15"]
           if i in set(c["cond"])]
    fig, axes = plt.subplots(4, 4, figsize=(7.2, 6.4), sharey=True)
    for ax, cid in zip(axes.flat, ids):
        s = c[(c["cond"] == cid) & (c["beta"] > 0)].sort_values("beta")
        z = c[(c["cond"] == cid) & (c["beta"] == 0)]
        ax.plot(s["beta"], s["mean"], "-o", ms=2, color=COLORS["RMFCM"], lw=1)
        ax.fill_between(s["beta"], s["mean"] - 1.96 * s["std"] / np.sqrt(s["count"]),
                        s["mean"] + 1.96 * s["std"] / np.sqrt(s["count"]), color=COLORS["RMFCM"], alpha=0.2)
        if not z.empty:
            ax.axhline(float(z["mean"].iloc[0]), color=COLORS["MFCM0"], lw=0.8, ls="--")
        if cid in H:
            hs = np.array(H[cid], float)
            hs = hs[np.isfinite(hs) & (hs > 0)]
            ax.vlines(hs, -0.05, 0.03, color=COLORS["Auto_RMFCM"], lw=0.3, alpha=0.4)
        ax.axvline(1.0, color=COLORS["RMFCM_Upper"], lw=0.6, ls=":")
        ax.set_xscale("log"); ax.set_title(cid); ax.set_ylim(-0.05, 1.05)
    for ax in axes.flat[len(ids):]:
        ax.set_visible(False)
    fig.suptitle(r"ARI vs normalized regularization $\beta=\lambda p^m$ (B = 100); dashed: $\beta=0$; ticks: H of each replica (Auto); dotted: $\beta=1$ (Upper)", fontsize=7)
    fig.tight_layout()
    save(fig, "fig06_beta_sensitivity")


def fig_fixed_proto():
    f = SUM / "diag_fixed_prototypes.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    d = d[~d["is_auto"]]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, vn in zip(axes, ["FCM_prototypes", "population_means"]):
        for cid, s in d[d["prototypes"] == vn].groupby("cond"):
            g = s.groupby("beta")["ARI"].mean()
            g = g[g.index > 0]
            ax.plot(g.index, g.values, "-o", ms=2, lw=0.9, label=cid)
        ax.set_xscale("log"); ax.set_title(f"fixed prototypes: {vn.replace('_', ' ')}")
        ax.set_xlabel(r"$\beta$"); ax.set_ylabel("ARI of the immediate assignment")
    axes[0].legend(fontsize=6, ncol=2)
    fig.suptitle("Immediate effect of the regularization at fixed prototypes (no prototype update; B = 30)", fontsize=8)
    fig.tight_layout()
    save(fig, "fig07_fixed_prototypes")


def fig_e08(df):
    f = SUM / "e08_table.csv"
    if not f.exists():
        return
    t = pd.read_csv(f)
    tau = t[t["cond"].str.contains("_tau")].copy()
    tau["tau"] = tau["cond"].str.extract(r"tau([0-9.e-]+)")[0].astype(float)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for b, mk in [("C01", "o"), ("C05", "s")]:
        s = tau[tau["cond"].str.contains(b)].sort_values("tau")
        x = np.where(s["tau"] > 0, s["tau"], 1e-10)
        axes[0].plot(x, s["lam"], mk + "-", ms=3, lw=0.8, label=b)
        axes[1].plot(x, s["nJplus"], mk + "-", ms=3, lw=0.8, label=b)
        axes[2].plot(x, s["Auto_RMFCM"], mk + "-", ms=3, lw=0.8, label=f"{b} Auto")
        axes[2].plot(x, s["MFCM0"], mk + ":", ms=3, lw=0.8, label=f"{b} MFCM0")
    for ax, yl in zip(axes, [r"$\lambda_{Auto}$ (median)", r"$|\mathcal{J}^+|$", "ARI"]):
        ax.set_xscale("log"); ax.set_xlabel(r"$\tau$ ($10^{-10}$ marks $\tau=0$)"); ax.set_ylabel(yl)
    axes[0].set_yscale("symlog", linthresh=1e-6)
    axes[2].legend(fontsize=5.5)
    fig.suptitle("E08: transition of a mostly-zero column from MAD = 0 to MAD > 0 (B = 100)", fontsize=8)
    fig.tight_layout()
    save(fig, "fig08_e08_transition")


def fig_dim(df):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    for ax, pre, lab in zip(axes, ["E03_fixed_p", "E03_grow_p", "E03_inv_p"],
                            ["fixed total signal (D = 3)", "growing signal (1 per dim)", "C03-like + noise dims"]):
        d = df[df["cond"].str.startswith(pre)].copy()
        if d.empty:
            ax.set_visible(False); continue
        d["p_"] = d["cond"].str.replace(pre, "", regex=False).astype(int)
        for meth in ["FCM", "FCM_S", "FCM_D", "GK", "MFCM0", "RMFCM", "RMFCM_Upper", "Auto_RMFCM"]:
            s = d[d["method"] == meth].groupby("p_")["ARI"].mean()
            ax.plot(s.index, s.values, "-o", ms=2, lw=0.9, color=COLORS[meth], label=meth.replace("_", "-"))
        ax.set_xscale("log"); ax.set_xlabel("p"); ax.set_title(lab)
    axes[0].set_ylabel("ARI"); axes[0].legend(fontsize=5.5)
    fig.suptitle("E03: dimensionality (B = 100)", fontsize=8)
    fig.tight_layout()
    save(fig, "fig09_dimensionality")


def fig_cost(df):
    t = df[df["family"].isin(["motivating"])].groupby("method")[["time_cpu", "ARI"]].mean()
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for meth, r in t.iterrows():
        if meth in COLORS:
            ax.scatter(r["time_cpu"], r["ARI"], color=COLORS[meth], s=18)
            ax.annotate(meth.replace("_", "-"), (r["time_cpu"], r["ARI"]), fontsize=5.5, xytext=(2, 2), textcoords="offset points")
    g = SUM / "grid_cost.csv"
    ax.set_xscale("log"); ax.set_xlabel("CPU s per replica (100 initializations)"); ax.set_ylabel("mean ARI (motivating)")
    save(fig, "fig11_cost")


if __name__ == "__main__":
    df, man = A.load("main", "confirm")
    fig_motivating_ari(df)
    p = SUM / "primary_confirm.csv"
    if p.exists():
        fig_primary(pd.read_csv(p))
    c = SUM / "factorial_cells.csv"
    if c.exists():
        fig_factorial(pd.read_csv(c))
    fig_sweeps(df)
    fig_beta()
    fig_fixed_proto()
    fig_e08(df)
    fig_dim(df)
    fig_cost(df)
    print("figures done")
