"""Figures in the style approved for the paper (constants imported from experiment_synthetic.py)."""
import io
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core import FIG_DIR, LABELS, STATES

from experiment_synthetic import SCATTER_COLORS, SCATTER_MARKERS, SCATTER_PANEL, SCATTER_STYLE  # noqa: E402

STATE_NAMES = list(STATES.values())


def _save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    for attempt in range(5):  # the previous file may be open in an image viewer
        try:
            (FIG_DIR / f"{name}.png").write_bytes(buf.getvalue())
            return
        except OSError:
            time.sleep(1 + attempt)


def m_selection(sel, m_used):
    with plt.rc_context(SCATTER_STYLE):
        fig, ax1 = plt.subplots(figsize=(2 * SCATTER_PANEL + 1.0, SCATTER_PANEL + 0.3))
        ax1.plot(sel["grid"], sel["Jbar"], marker="o", color=SCATTER_COLORS[0], label=r"$\bar{J}$")
        ax1.set_xlabel("Fuzzifier $m$")
        ax1.set_ylabel(r"Mean objective function $\bar{J}$")
        ax2 = ax1.twinx()
        for key, lab, mk, col in (("d1", r"$d\bar{J}/dm$", "x", SCATTER_COLORS[1]),
                                  ("d2", r"$d^2\bar{J}/dm^2$", "s", SCATTER_COLORS[2]),
                                  ("d3", r"$d^3\bar{J}/dm^3$", "^", SCATTER_COLORS[3])):
            ax2.plot(sel["grid"], sel[key], marker=mk, color=col, linestyle="--", linewidth=0.9, label=lab)
        ax2.set_ylabel("Derivatives")
        ax2.grid(False)
        ax1.axvline(m_used, color="0.3", linestyle=":", linewidth=1)
        ax1.text(m_used, ax1.get_ylim()[1], rf" $\hat m^{{(3)}}={m_used:g}$", va="top", fontsize=8)
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, fontsize=7, frameon=False, loc="upper right")
        fig.tight_layout()
        _save(fig, "m_selection")


def _heat(ax, M, rows, cols, fmt, cmap, center):
    M = np.asarray(M, float)
    lim = np.nanmax(np.abs(M))
    ax.imshow(M, cmap=cmap, aspect="auto", vmin=-lim if center else None, vmax=lim if center else None)
    ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=7)


def heatmaps(panels, name, fmt="{:.2f}", cmap="RdBu_r", center=True):
    with plt.rc_context(SCATTER_STYLE):
        fig, axes = plt.subplots(1, len(panels), figsize=(len(panels) * (SCATTER_PANEL + 0.5) + 0.6, 2.3),
                                 squeeze=False)
        for ax, (t, df) in zip(axes[0], panels):
            _heat(ax, df.to_numpy(), list(df.index), [LABELS[c] for c in df.columns], fmt, cmap, center)
            ax.set_title(t, fontsize=9, pad=6)
        fig.tight_layout()
        _save(fig, name)


def coherence(ctr, d, a, homog, rho_ctr, rho_a):
    with plt.rc_context(SCATTER_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(2 * SCATTER_PANEL + 2.0, SCATTER_PANEL + 0.9))
        for k, s in enumerate(STATE_NAMES):
            axes[0].scatter(d.loc[s], ctr.loc[s], marker=SCATTER_MARKERS[k], c=SCATTER_COLORS[k], s=30,
                            edgecolors="black", linewidths=0.3, label=s)
            axes[1].scatter(homog.loc[s], a.loc[s], marker=SCATTER_MARKERS[k], c=SCATTER_COLORS[k], s=30,
                            edgecolors="black", linewidths=0.3, label=s)
            for v in ctr.columns:
                axes[0].annotate(v, (d.loc[s, v], ctr.loc[s, v]), fontsize=5.5, xytext=(2, 2), textcoords="offset points")
                axes[1].annotate(v, (homog.loc[s, v], a.loc[s, v]), fontsize=5.5, xytext=(2, 2),
                                 textcoords="offset points")
        axes[0].set_xlabel("|d| (diagnosis vs rest)")
        axes[0].set_ylabel(r"$\mathrm{CTR}(i,j)$")
        axes[0].set_title(f"(a) Spearman = {rho_ctr:.2f}", fontsize=9, y=-0.4)
        axes[1].set_xlabel("1/SD within diagnosis")
        axes[1].set_ylabel(r"$a_{ij}$")
        axes[1].set_title(f"(b) Spearman = {rho_a:.2f}", fontsize=9, y=-0.4)
        axes[0].legend(fontsize=6.5, frameon=False, loc="upper right")
        fig.tight_layout()
        _save(fig, "interpretation_coherence")


def memberships(Xdf, states, memb, correct):
    with plt.rc_context(SCATTER_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(2 * SCATTER_PANEL + 0.8, SCATTER_PANEL + 0.35))
        top = memb.max(axis=1)
        for k, s in enumerate(STATE_NAMES):
            m = states == s
            axes[0].scatter(Xdf.loc[m, "T4"], Xdf.loc[m, "TSH"], marker=SCATTER_MARKERS[k], c=SCATTER_COLORS[k],
                            s=16, alpha=np.clip(top[m], 0.2, 1), edgecolors="black", linewidths=0.2, label=s)
        axes[0].set_xlabel("Total T4 (z)")
        axes[0].set_ylabel("log basal TSH (z)")
        axes[0].set_title("(a) Opacity = largest membership", fontsize=9, y=-0.52)
        data = [top[correct], top[~correct]]
        axes[1].boxplot(data, widths=0.5, showfliers=False)
        for j, v in enumerate(data, start=1):
            axes[1].scatter(np.full(len(v), j) + np.random.default_rng(0).uniform(-0.12, 0.12, len(v)), v, s=8,
                            c=SCATTER_COLORS[0 if j == 1 else 3], alpha=0.6, edgecolors="none")
        axes[1].set_xticks([1, 2], [f"Concordant\n(n={correct.sum()})", f"Discordant\n(n={(~correct).sum()})"])
        axes[1].set_ylabel("Largest membership")
        axes[1].set_title("(b)", fontsize=9, y=-0.52)
        from matplotlib.lines import Line2D
        h = [Line2D([], [], linestyle="", marker=SCATTER_MARKERS[k], markerfacecolor=SCATTER_COLORS[k],
                    markeredgecolor="black", markeredgewidth=0.3, markersize=5) for k in range(len(STATE_NAMES))]
        axes[0].legend(h, STATE_NAMES, fontsize=6.5, frameon=False, loc="upper right")
        fig.tight_layout()
        _save(fig, "memberships")


def stability(stab):
    with plt.rc_context(SCATTER_STYLE):
        fig, ax = plt.subplots(figsize=(2 * SCATTER_PANEL + 0.4, SCATTER_PANEL))
        x = np.arange(len(STATE_NAMES))
        w = 0.8 / len(stab)
        for o, (meth, s) in enumerate(stab.items()):
            ax.bar(x + (o - (len(stab) - 1) / 2) * w, s, width=w * 0.95, color=SCATTER_COLORS[o],
                   edgecolor="black", linewidth=0.3, label=meth)
        ax.axhline(0.75, color="0.3", linestyle=":", linewidth=1)
        ax.set_xticks(x, STATE_NAMES)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Mean bootstrap Jaccard")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        _save(fig, "stability")
