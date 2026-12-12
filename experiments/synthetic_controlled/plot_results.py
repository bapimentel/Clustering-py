"""Figures of the controlled synthetic study (PDF + PNG in figures/).

Fixed colour per method (colour-blind-safe palette), equal axes in 2-D geometry plots,
diverging scale centred at zero for differences, n of replicas in every caption.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import generators as gen  # noqa: E402

FIG = HERE / "figures"
SUM = HERE / "results" / "summaries"
COLORS = {"FCM": "#4477AA", "FCM_S": "#66CCEE", "FCM_D": "#228833", "GK": "#CCBB44", "MFCM": "#BBBBBB",
          "FCM_WD": "#AA3377", "MFCM0": "#777777", "RMFCM": "#EE6677", "RMFCM_Upper": "#EE9944", "Auto_RMFCM": "#CC3311"}
ORDER = ["FCM", "FCM_S", "FCM_D", "GK", "MFCM", "FCM_WD", "MFCM0", "RMFCM", "RMFCM_Upper", "Auto_RMFCM"]
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "mathtext.fontset": "cm"})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def ellipse(ax, mu, S, color):
    w, V = np.linalg.eigh(np.asarray(S, float))
    ang = np.degrees(np.arctan2(V[1, -1], V[0, -1]))
    for k in (1, 2):
        ax.add_patch(Ellipse(mu, 2 * k * np.sqrt(w[-1]), 2 * k * np.sqrt(w[0]), angle=ang, fill=False,
                             ec=color, lw=0.8, ls="-" if k == 1 else "--"))


def fig_motivating(block="confirm", rep=0):
    man = {c["id"]: c for c in json.loads((HERE / "config" / "design.json").read_text(encoding="utf-8"))}
    ids = ["C00", "C01", "C02", "C03", "C04", "C05", "C06", "C07", "C08", "C09", "C10", "C11", "C12", "C13", "C14", "C15"]
    fig, axes = plt.subplots(4, 4, figsize=(7.2, 7.2))
    for ax, cid in zip(axes.flat, ids):
        c = man[cid]
        s = gen.sample(c, block, rep)
        X, y = s["X"], s["y"]
        for i, col in enumerate(["#4477AA", "#EE6677"]):
            ax.scatter(X[y == i, 0], X[y == i, 1], s=3, c=col, alpha=0.5, lw=0)
            ellipse(ax, s["mus"][i], s["Sigmas"][i], "k" if i == 0 else "#AA3377")
            ax.plot(*s["mus"][i], "k+", ms=7, mew=1.2)
        ax.set_xlim(-12, 14); ax.set_ylim(-12, 14); ax.set_aspect("equal")
        ax.set_title(f"{cid}: {c['intervention'][:38]}", fontsize=6.5)
    fig.suptitle(f"Motivating paired scenarios (replica {rep} of block '{block}', predefined; n = 500; ellipses: 1 and 2 SD)", fontsize=8)
    fig.tight_layout()
    save(fig, "fig01_motivating")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "motivating"
    if what == "motivating":
        fig_motivating()
