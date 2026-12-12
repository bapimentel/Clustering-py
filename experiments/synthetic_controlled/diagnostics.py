"""Diagnostics of the regularization mechanism (Sections 9 and 9.1 of the prompt).

1. decision_maps(): S_ik, delta_ik and the hard decision on a 2-D mesh for fixed
   prototypes (deterministic example of 3.4, prototypes sharing a coordinate, partial
   coincidence, a control without coincidences), for lambda from 0 to the
   Euclidean-dominated limit. Same mesh and prototypes for every lambda.
2. fixed_prototypes(): on the first B replicas of selected conditions, prototypes are
   fixed (a) to label-free common prototypes = the best FCM solution of that replica
   (same initial index sets as the main protocol) and (b) to the population means
   (theoretical diagnostic only); lambda varies over the normalized grid and we record
   ARI of the immediate assignment, the share of objects whose decision changes with
   respect to lambda = 0, aggregated masses, G and gamma quantiles.
3. trajectories(): full optimization from the same initial prototypes, recording
   J_local, J_global and gamma_J per iteration for MFCM0, RMFCM, Upper and Auto.
Outputs: results/summaries/diag_*.csv and figures/diag_*.pdf/png.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import core  # noqa: E402
import generators as gen  # noqa: E402
import run_experiments as rx  # noqa: E402
from methods import RMFCM as R  # noqa: E402
from methods.FCM import FCM  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

SUM = HERE / "results" / "summaries"
FIG = HERE / "figures"
LAMS_MAP = [0.0, 1 / 196, 0.02, 0.25, 10.0]


def decision_maps():
    import matplotlib.pyplot as plt
    configs = {
        "example 3.4: v1=(0,10), v2=(1,1)": np.array([[0.0, 10.0], [1.0, 1.0]]),
        "shared X coordinate: v1=(0,-2), v2=(0,2)": np.array([[0.0, -2.0], [0.0, 2.0]]),
        "partial coincidence: v1=(0,0), v2=(3,0.5)": np.array([[0.0, 0.0], [3.0, 0.5]]),
        "control, no shared coordinate: v1=(-2,-1), v2=(2,1)": np.array([[-2.0, -1.0], [2.0, 1.0]]),
    }
    g = np.linspace(-6, 12, 361)
    xx, yy = np.meshgrid(g, g)
    P = np.column_stack([xx.ravel(), yy.ravel()])
    rows = []
    plt.rcParams.update({"font.family": "serif", "font.size": 8})
    fig, axes = plt.subplots(len(configs), len(LAMS_MAP), figsize=(2.0 * len(LAMS_MAP), 2.0 * len(configs)), squeeze=False)
    for r, (name, V) in enumerate(configs.items()):
        D = core.distances(P, V)
        base = None
        for cidx, lam in enumerate(LAMS_MAP):
            U, Z = R.update_membership(D, 2.0, lam)
            dec = np.argmax(Z, axis=1)
            if base is None:
                base = dec
            A, B, S = core.reduced_costs(D, 2.0, lam)
            rows.append({"config": name, "lam": lam, "share_group1": float(np.mean(dec == 0)),
                         "changed_vs_lam0": float(np.mean(dec != base)), "min_S": float(S.min()),
                         "zero_S_points": int((S <= 0).sum()),
                         "bound_ok": bool(np.all(S <= (lam + 0.25) * B * (1 + 1e-12)) and np.all(S >= lam * B * (1 - 1e-12)))})
            ax = axes[r, cidx]
            ax.imshow(Z[:, 0].reshape(xx.shape), origin="lower", extent=[g[0], g[-1], g[0], g[-1]], cmap="RdBu",
                      vmin=0, vmax=1, interpolation="nearest")
            ax.contour(xx, yy, dec.reshape(xx.shape), levels=[0.5], colors="k", linewidths=0.6)
            ax.plot(V[:, 0], V[:, 1], "k*", ms=7)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(f"$\\lambda$={lam:.4g}")
            if cidx == 0:
                ax.set_ylabel(name.split(":")[0], fontsize=7)
    fig.suptitle("Aggregated membership $\\delta_{1k}$ (colour) and hard decision (black) at fixed prototypes, m = p = 2", fontsize=9)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"diag_decision_maps.{ext}", dpi=200)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(SUM / "diag_decision_maps.csv", index=False)


def fixed_prototypes(cond_ids=("C00", "C01", "C03", "C04", "C05", "C02", "C11", "C12"), B=30, block="confirm", R_init=20):
    man = {c["id"]: c for c in json.loads((HERE / "config" / "design.json").read_text(encoding="utf-8"))}
    betas = sorted(set(rx.GRID_BETA + [1.0]))
    rows = []
    for cid in cond_ids:
        cond = man[cid]
        for rep in range(B):
            s = gen.sample(cond, block, rep)
            X, y = s["X"], s["y"]
            p, m = X.shape[1], 2.0
            cal = core.calibrate(X, m)
            best = None
            for ctr in rx.init_sets(block, rep, len(y), 2, R_init):
                res = FCM(X, ctr, m)
                if best is None or res[0] < best[0]:
                    best = res
            W = np.asarray(best[2]) ** m
            V_fcm = (W.T @ X) / W.sum(axis=0)[:, None]
            for vname, V in [("FCM_prototypes", V_fcm), ("population_means", np.asarray(s["mus"]))]:
                D = core.distances(X, V)
                base = None
                for b in betas + [cal["H"] if cal["status"] == "ok" else 0.0]:
                    lam = b * p ** (-m)
                    U, Z = R.update_membership(D, m, lam)
                    dec = np.argmax(Z, axis=1)
                    if base is None:
                        base = dec
                    A, Bc, S = core.reduced_costs(D, m, lam)
                    Gm = np.where(Bc > 0, p ** m * A / np.where(Bc > 0, Bc, 1), np.nan)
                    gm = np.where(S > 0, lam * Bc / np.where(S > 0, S, 1), np.nan)
                    rows.append({"cond": cid, "rep": rep, "prototypes": vname, "beta": b, "lam": lam,
                                 "is_auto": b == (cal["H"] if cal["status"] == "ok" else 0.0) and b not in betas,
                                 "ARI": adjusted_rand_score(y, dec), "changed_vs_lam0": float(np.mean(dec != base)),
                                 "mass_min": float(Z.sum(axis=0).min()), "G_q50": float(np.nanmedian(Gm)),
                                 "gamma_q50": float(np.nanmedian(gm)) if np.isfinite(gm).any() else np.nan, "H": cal["H"]})
    df = pd.DataFrame(rows)
    df.to_csv(SUM / "diag_fixed_prototypes.csv", index=False)
    return df


def trajectories(cond_ids=("C01", "C03", "C05"), rep=0, block="confirm"):
    man = {c["id"]: c for c in json.loads((HERE / "config" / "design.json").read_text(encoding="utf-8"))}
    rows = []
    for cid in cond_ids:
        s = gen.sample(man[cid], block, rep)
        X = s["X"]
        p, m = X.shape[1], 2.0
        cal = core.calibrate(X, m)
        ctr = rx.init_sets(block, rep, len(X), 2, 1)[0]
        for name, lam in [("MFCM0", 0.0), ("RMFCM", 1e-3), ("RMFCM_Upper", p ** -m), ("Auto_RMFCM", cal["lam"])]:
            r = core.run_rmfcm(X, ctr, m, lam, trace=True)
            for t, (jl, jg) in enumerate(r["trace"]):
                den = jl + lam * jg
                rows.append({"cond": cid, "method": name, "iter": t, "J_local": jl, "J_global": jg, "lam": lam,
                             "gamma_J": lam * jg / den if den > 0 else np.nan,
                             "ARI_final": adjusted_rand_score(s["y"], r["labels"])})
    pd.DataFrame(rows).to_csv(SUM / "diag_trajectories.csv", index=False)


if __name__ == "__main__":
    SUM.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "maps"):
        decision_maps()
    if what in ("all", "fixed"):
        fixed_prototypes()
    if what in ("all", "traj"):
        trajectories()
    print("done")
