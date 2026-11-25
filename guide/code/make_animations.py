"""Animated GIFs of the guide (and one still 'keyframes' strip per GIF for the PDF).

Usage:  python make_animations.py [--out ../figures]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Wedge  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from clustering_basics import fcm, gk, kmeans, mfcm, best_of, fuzzy_memberships, share_matrix  # noqa: E402
import make_figures as mf  # noqa: E402  (same colors, style and data)

C, GROUP, MARK = mf.C, mf.GROUP, mf.MARK
OUT = HERE.parent / "figures"


def grab(fig):
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())


def write(name, frames, durations, keyframes):
    pal = [f.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    pal[0].save(OUT / f"{name}.gif", save_all=True, append_images=pal[1:], duration=durations, loop=0,
                optimize=True, disposal=2)
    keys = [frames[i] for i in keyframes]
    w, h = keys[0].size
    strip = Image.new("RGB", (w * 2, h * ((len(keys) + 1) // 2)), "white")
    for n, k in enumerate(keys):
        strip.paste(k, ((n % 2) * w, (n // 2) * h))
    strip.save(OUT / f"{name}_frames.png")
    print("saved", name, len(frames), "frames,", round((OUT / f"{name}.gif").stat().st_size / 1e6, 2), "MB")


def lerp(a, b, s):
    return (1 - s) * np.asarray(a) + s * np.asarray(b)


# ---------------------------------------------------------------------------
def anim_kmeans_toy():
    X, Y0 = mf.TOY, mf.TOY_START
    km = kmeans(X, Y0)
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=80)
    frames, dur = [], []

    def draw(Y, labels, title, sub):
        ax.clear()
        if labels is None:
            ax.scatter(*X.T, s=90, c=C["muted"], edgecolors="white", zorder=3)
        else:
            mf.bisector(ax, *Y, (0, 8.2), color=C["muted"], lw=1.0, zorder=1)
            mf.scatter_groups(ax, X, labels, s=90)
        mf.label_toy(ax)
        mf.prototypes(ax, np.asarray(Y), s=190)
        mf.toy_axes(ax)
        ax.set_title(title + "\n" + sub, fontsize=10.5)
        frames.append(grab(fig))

    draw(Y0, None, "Início", "protótipos = clientes A e C"); dur.append(1600)
    Y = Y0
    for h in km["history"]:
        draw(Y, h["labels"], f"Iteração {h['t']}, passo 1: alocar", "cada cliente vai para o protótipo mais próximo")
        dur.append(1500)
        for s in np.linspace(0, 1, 7)[1:]:
            draw(lerp(Y, h["Y"], s), h["labels"], f"Iteração {h['t']}, passo 2: atualizar",
                 f"protótipos vão para as médias dos grupos   J = {h['J']:.2f}")
            dur.append(140)
        dur[-1] = 1300
        Y = h["Y"]
    draw(Y, km["labels"], "Fim", "nenhum cliente mudou de grupo: J = 12.00"); dur.append(2500)
    plt.close(fig)
    write("anim_kmeans_toy", frames, dur, [0, 1, 8, len(frames) - 1])


def anim_fcm_toy():
    X, Y0 = mf.TOY, mf.TOY_START
    res = fcm(X, Y0, m=2.0)
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=80)
    frames, dur = [], []
    Y = Y0
    for h in res["history"]:
        for s in np.linspace(0, 1, 5)[1:]:
            ax.clear()
            Yi = lerp(Y, h["Y"], s)
            D = mf.squared_euclidean(X, Yi)
            U = fuzzy_memberships(D, 2.0)
            for p, u in zip(X, U):
                mf.pie(ax, p, u, 0.3)
            mf.label_toy(ax, dx=-0.3, dy=0.3)
            mf.prototypes(ax, Yi, s=180)
            mf.toy_axes(ax)
            ax.set_title(f"FCM, iteração {h['t']}:  J = {h['J']:.3f}\npizzas = pertinências (azul grupo 1, laranja grupo 2)",
                         fontsize=10.5)
            frames.append(grab(fig)); dur.append(160)
        dur[-1] = 700 if h["t"] < 4 else 350
        Y = h["Y"]
    dur[-1] = 2600
    plt.close(fig)
    write("anim_fcm_toy", frames, dur, [0, 3, 11, len(frames) - 1])


def anim_moving_point():
    y1, y2 = np.array([2.0, 2.0]), np.array([6.0, 5.0])
    path = [lerp(y1, y2, s) + np.array([-0.6, 0.8]) * np.sin(np.pi * s) * 0.6 for s in np.linspace(0.05, 0.95, 31)]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), dpi=80, gridspec_kw=dict(width_ratios=[1.1, 1]))
    frames, dur = [], []
    for P in path:
        d = mf.squared_euclidean(P[None], np.array([y1, y2]))[0]
        u_f = d[1] / d.sum()
        u_h = 1.0 if d[0] < d[1] else 0.0
        ax = axes[0]; ax.clear()
        mf.bisector(ax, y1, y2, (0, 8.2), color=C["muted"], lw=1.0)
        mf.prototypes(ax, np.array([y1, y2]), s=190)
        ax.scatter(*P, marker="D", s=80, c=C["ink"], zorder=7)
        ax.plot([P[0], y1[0]], [P[1], y1[1]], color=C["g1"], lw=1.2)
        ax.plot([P[0], y2[0]], [P[1], y2[1]], color=C["g2"], lw=1.2)
        mf.toy_axes(ax)
        ax.set_title(f"distâncias ao quadrado: d1 = {d[0]:.1f}, d2 = {d[1]:.1f}", fontsize=10.5)
        ax = axes[1]; ax.clear()
        for row, (lab, u) in enumerate((("K-means", u_h), ("fuzzy, m = 2", u_f))):
            ax.barh(1 - row, u, color=C["g1"], height=0.5, edgecolor="white", linewidth=2)
            ax.barh(1 - row, 1 - u, left=u, color=C["g2"], height=0.5, edgecolor="white", linewidth=2)
            ax.text(-0.03, 1 - row, lab, ha="right", va="center", fontsize=10)
            ax.text(0.5, 1 - row + 0.38, f"grupo 1: {u:.2f}    grupo 2: {1 - u:.2f}", ha="center", fontsize=9.5)
        ax.set_xlim(0, 1); ax.set_ylim(-0.5, 1.6); ax.set_yticks([]); ax.grid(False)
        ax.set_title("pertinência do ponto preto", fontsize=10.5)
        frames.append(grab(fig)); dur.append(180)
    dur[0] = dur[-1] = 1200
    plt.close(fig)
    write("anim_moving_point", frames, dur, [0, 10, 15, 25])


def anim_m_effect():
    X, y = mf.blobs2_data()
    lo, hi = X.min(0) - 0.6, X.max(0) + 0.6
    xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], 180), np.linspace(lo[1], hi[1], 130))
    G = np.column_stack([xx.ravel(), yy.ravel()])
    fig, ax = plt.subplots(figsize=(6.6, 4.6), dpi=80)
    frames, dur = [], []
    ms = np.r_[np.linspace(1.1, 2, 6), np.linspace(2.3, 5, 7)]
    for mm in np.r_[ms, ms[::-1][1:-1]]:
        r = fcm(X, X[[0, 150]], m=mm)
        Ug = fuzzy_memberships(mf.squared_euclidean(G, r["Y"]) + 1e-12, mm)[:, 0].reshape(xx.shape)
        ax.clear()
        ax.contourf(xx, yy, Ug, levels=np.linspace(0, 1, 11), cmap=mf.MEMB_CMAP, alpha=0.65)
        ax.contour(xx, yy, Ug, levels=[0.5], colors=[C["ink"]], linewidths=1)
        ax.scatter(*X.T, s=10, c=C["ink2"], alpha=0.5, linewidths=0)
        mf.prototypes(ax, r["Y"], s=150)
        ax.set_aspect("equal")
        ax.set_title(f"Pertinência FCM ao grupo 1 com m = {mm:.2f}\n(azul = 1, cinza = 0.5, laranja = 0)", fontsize=10.5)
        frames.append(grab(fig)); dur.append(450)
    dur[0] = 1300
    dur[len(ms) - 1] = 1300
    plt.close(fig)
    write("anim_m_effect", frames, dur, [0, 5, 9, len(ms) - 1])


def anim_gk_rows():
    X, y = mf.rows_data()
    start = X[[5, 150]]
    res = gk(X, start, m=2.0)
    fig, ax = plt.subplots(figsize=(8.4, 3.6), dpi=80)
    frames, dur = [], []
    for h in res["history"]:
        ax.clear()
        lab = h["U"].argmax(1)
        mf.scatter_groups(ax, X, lab, s=14)
        mf.prototypes(ax, h["Y"], s=150)
        for i in range(2):
            mf.cov_ellipse(ax, h["Y"][i], h["F"][i], nstd=2.0, ec=GROUP[i], lw=1.6)
        ax.set_xlim(-8.5, 8.5); ax.set_ylim(-1.8, 4.0); ax.set_aspect("equal")
        ax.set_title(f"GK, iteração {h['t']}: cada grupo aprende sua elipse   (J = {h['J']:.1f})", fontsize=10.5)
        frames.append(grab(fig)); dur.append(700 if h["t"] < 6 else 350)
    dur[-1] = 2500
    plt.close(fig)
    n = len(frames)
    write("anim_gk_rows", frames, dur, [0, min(2, n - 1), min(5, n - 1), n - 1])


def anim_mfcm_rows():
    X, y = mf.two_rows_data()
    r0 = best_of(mfcm, X, 2, n_starts=40)
    res = mfcm(X, X[r0["start"]], m=2.0)
    for a, b in ((0, 1), (3, 40), (7, 120), (12, 60)):     # a start inside one row shows more movement
        cand = mfcm(X, X[[a, b]], m=2.0)
        if abs(cand["J"] - r0["J"]) < 1e-3 and cand["iterations"] > res["iterations"]:
            res = cand
    if mf.align(res["U"], y) != [0, 1]:                     # group 1 = upper row, as in the figures
        res = mfcm(X, res["history"][0]["Y_before"][::-1], m=2.0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), dpi=80, gridspec_kw=dict(width_ratios=[2.2, 1]))
    frames, dur = [], []
    for h in res["history"]:
        ax = axes[0]; ax.clear()
        U = h["U"]
        ax.scatter(*X.T, s=12, c=U[:, 0], cmap=mf.MEMB_CMAP, vmin=0, vmax=1, edgecolors="none")
        mf.prototypes(ax, h["Y"], s=140)
        ax.set_ylim(-0.42, 0.24); ax.set_xlim(-6.6, 6.6)
        ax.set_xlabel("variável 1"); ax.set_ylabel("variável 2 (esticada)")
        ax.set_title(f"MFCM, iteração {h['t']}: cor = pertinência ao grupo 1", fontsize=10.5)
        ax = axes[1]; ax.clear()
        A = share_matrix(h["Uv"])
        for i in range(2):
            ax.barh(1 - i, A[i, 0], color=mf.VAR_SHADE[(i, 0)], height=0.55, edgecolor="white", linewidth=1.5)
            ax.barh(1 - i, A[i, 1], left=A[i, 0], color=mf.VAR_SHADE[(i, 1)], height=0.55, edgecolor="white",
                    linewidth=1.5)
            ax.text(0.98, 1 - i, f"var 2: {A[i, 1]:.2f}", ha="right", va="center", fontsize=9, color="white",
                    weight="semibold")
        ax.set_yticks([1, 0]); ax.set_yticklabels(["grupo 1", "grupo 2"]); ax.set_xlim(0, 1)
        ax.grid(False)
        ax.set_title("matriz de participação A\n(claro = variável 1, escuro = variável 2)", fontsize=10)
        frames.append(grab(fig)); dur.append(650)
    dur[-1] = 2500
    plt.close(fig)
    n = len(frames)
    write("anim_mfcm_rows", frames, dur, [0, min(1, n - 1), min(3, n - 1), n - 1])


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    OUT = Path(ap.parse_args().out)
    OUT.mkdir(parents=True, exist_ok=True)
    mf.setup_style()
    anim_kmeans_toy()
    anim_moving_point()
    anim_fcm_toy()
    anim_m_effect()
    anim_gk_rows()
    anim_mfcm_rows()


if __name__ == "__main__":
    main()
