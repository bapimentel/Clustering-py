"""Generate every figure and every number used in the clustering guide.

Usage
-----
    python make_figures.py                     # looks for ../datasets upwards
    python make_figures.py --datasets PATH     # folder with iris.txt and wdbc.data

Outputs
-------
    ../figures/*.png    the figures embedded in the guide
    ../numbers.md       every table / number quoted in the guide, recomputed

Only numpy, matplotlib and scipy are needed (scikit-learn is optional and
only used for the Adjusted Rand Index if it is installed).
"""
from __future__ import annotations

import argparse
import itertools
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.patches import Ellipse, FancyBboxPatch, Wedge  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from clustering_basics import (  # noqa: E402
    adaptive_distance,
    best_of,
    fcm,
    fuzzy_memberships,
    gk,
    kmeans,
    mfcm,
    share_matrix,
    squared_euclidean,
    vote_matrix,
    votes,
)

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# ---------------------------------------------------------------------------
# Colors (validated: groups = all-pairs CVD-safe; methods = all-pairs CVD-safe)
# ---------------------------------------------------------------------------
C = dict(
    g1="#2a78d6", g2="#eb6834", g3="#1baf7a",          # groups / classes
    fcm="#6250d6", gk="#008300", mfcm="#e87ba4",       # methods
    ink="#0b0b0b", ink2="#52514e", muted="#898781",
    grid="#e1e0d9", axis="#c3c2b7", neutral="#f0efec", surface="#ffffff",
)
GROUP = [C["g1"], C["g2"], C["g3"]]
MARK = ["o", "s", "^"]
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]  # ordinal blue
METHOD_COLOR = {"FCM": C["fcm"], "GK": C["gk"], "MFCM": C["mfcm"]}
METHOD_MARK = {"FCM": "o", "GK": "s", "MFCM": "^"}


def blend(c1, c2, t):
    a, b = np.array(to_rgb(c1)), np.array(to_rgb(c2))
    return tuple((1 - t) * a + t * b)


# membership in group 1: orange (0) -> neutral gray (0.5) -> blue (1)
MEMB_CMAP = LinearSegmentedColormap.from_list("membership", [
    (0.0, C["g2"]), (0.25, blend(C["g2"], C["neutral"], 0.55)), (0.5, C["neutral"]),
    (0.75, blend(C["g1"], C["neutral"], 0.55)), (1.0, C["g1"])])
SEQ_CMAP = LinearSegmentedColormap.from_list("certainty", ["#eef4fc", "#9ec5f4", "#3987e5", "#184f95"])

FIG = None   # set in main()
NUM = []     # lines of numbers.md


def setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "semibold",
        "axes.titlelocation": "left", "axes.titlepad": 8,
        "axes.labelsize": 9.5, "axes.labelcolor": C["ink2"], "axes.titlecolor": C["ink"],
        "axes.edgecolor": C["axis"], "axes.linewidth": 0.8,
        "xtick.color": C["axis"], "ytick.color": C["axis"],
        "xtick.labelcolor": C["ink2"], "ytick.labelcolor": C["ink2"],
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 8.5,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.dpi": 160, "savefig.bbox": "tight", "savefig.pad_inches": 0.1,
        "mathtext.fontset": "dejavusans",
    })


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("saved", name)


def note(line=""):
    NUM.append(line)


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join([" --- "] * len(header)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def fmt(x, d=3):
    return f"{x:.{d}f}"


def ari(a, b):
    """Adjusted Rand Index (Hubert & Arabie), no external dependency."""
    a, b = np.asarray(a), np.asarray(b)
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    M = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(M, (ai, bi), 1)
    comb = lambda x: x * (x - 1) / 2.0  # noqa: E731
    s_ij = comb(M).sum()
    s_a, s_b = comb(M.sum(1)).sum(), comb(M.sum(0)).sum()
    expected = s_a * s_b / comb(len(a))
    return (s_ij - expected) / (0.5 * (s_a + s_b) - expected)


def fuzzy_rand(U, ref):
    """Fuzzy Rand index FR: same formula as FR_Index in metrics.py of Clustering-py.

    For a pair of objects (a, b), E = 1 - ||u_a - u_b||^2 / k is the degree to which the
    partition puts them together (1 for the reference when they share a class, 1 - 2/k when
    they do not). FR = 1 - mean over all pairs of |E_partition - E_reference|.
    """
    U = np.asarray(U, float)
    classes, r = np.unique(ref, return_inverse=True)
    n, k = U.shape
    pairs = n * (n - 1) / 2.0
    sum_all = n * np.sum((U - U.mean(0)) ** 2)           # sum over all pairs of ||u_a - u_b||^2
    sum_same, pairs_same = 0.0, 0.0
    for c in range(len(classes)):
        Uc = U[r == c]
        if len(Uc) > 1:
            sum_same += len(Uc) * np.sum((Uc - Uc.mean(0)) ** 2)
        pairs_same += len(Uc) * (len(Uc) - 1) / 2.0
    total = (2.0 * (pairs - pairs_same) + 2.0 * sum_same - sum_all) / k
    return 1.0 - total / pairs


def fr_uniform(ref, k):
    """FR of the uninformative answer (every membership equal to 1/k)."""
    return fuzzy_rand(np.full((len(ref), k), 1.0 / k), ref)


def mfcm_grid(res, G, m=2.0):
    """Per-variable MFCM memberships u_ijv on arbitrary points G, shape (len(G), k, p)."""
    Dv = (G[:, None, :] - res["Y"][None]) ** 2 + 1e-12
    inv = Dv ** (-1.0 / (m - 1.0))
    return inv / inv.sum(axis=(1, 2), keepdims=True)


def align(U, ref):
    """Reorder the columns of U so that group i matches reference class i."""
    k = U.shape[1]
    classes = np.unique(ref)
    lab = U.argmax(1)
    best, best_perm = -1, None
    for perm in itertools.permutations(range(k)):
        agree = sum(np.sum((lab == perm[c]) & (ref == classes[c])) for c in range(k))
        if agree > best:
            best, best_perm = agree, perm
    return list(best_perm)


def reorder(res, perm):
    """Return copies of U / Y / A ordered by perm."""
    out = dict(res)
    out["U"] = res["U"][:, perm]
    out["Y"] = res["Y"][perm]
    if "Uv" in res:
        out["Uv"] = res["Uv"][:, perm, :]
    if "A" in res:
        out["A"] = [res["A"][p] for p in perm]
        out["F"] = [res["F"][p] for p in perm]
    out["labels"] = out["U"].argmax(1)
    return out


def membership_on_grid(method, res, G, m=2.0):
    Y = res["Y"]
    if method == "FCM":
        return fuzzy_memberships(squared_euclidean(G, Y) + 1e-12, m)
    if method == "GK":
        D = np.column_stack([adaptive_distance(G, Y[i], res["A"][i]) for i in range(len(Y))])
        return fuzzy_memberships(D + 1e-12, m)
    Dv = (G[:, None, :] - Y[None]) ** 2 + 1e-12          # MFCM
    inv = Dv ** (-1.0 / (m - 1.0))
    return (inv / inv.sum(axis=(1, 2), keepdims=True)).sum(-1)


def cov_ellipse(ax, mean, cov, nstd=2.0, **kw):
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    w, h = 2 * nstd * np.sqrt(np.maximum(vals, 1e-12))
    ax.add_patch(Ellipse(mean, w, h, angle=angle, fill=False, **kw))


def scatter_groups(ax, X, labels, s=46, k=None, alpha=1.0, markers=True, zorder=3):
    k = k or (labels.max() + 1)
    for i in range(k):
        sel = labels == i
        ax.scatter(X[sel, 0], X[sel, 1], s=s, c=GROUP[i], marker=MARK[i] if markers else "o",
                   edgecolors="white", linewidths=0.8, alpha=alpha, zorder=zorder,
                   label=f"Group {i + 1}")


def prototypes(ax, Y, filled=True, s=170, zorder=6):
    for i, y in enumerate(Y):
        if filled:
            ax.scatter(*y, marker="X", s=s, c=GROUP[i], edgecolors="white", linewidths=1.2, zorder=zorder)
        else:
            ax.scatter(*y, marker="X", s=s, facecolors="white", edgecolors=GROUP[i], linewidths=1.6,
                       zorder=zorder)


def bisector(ax, a, b, xlim, **kw):
    a, b = np.asarray(a, float), np.asarray(b, float)
    nrm = b - a
    c = (b @ b - a @ a) / 2.0
    xs = np.linspace(*xlim, 50)
    if abs(nrm[1]) > 1e-9:
        ax.plot(xs, (c - nrm[0] * xs) / nrm[1], **kw)
    else:
        ax.axvline(c / nrm[0], **kw)


def box(ax, xy, text, w, h, ec=C["axis"], fc="white", lw=1.0, fs=9.5, weight="normal", color=None):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=lw))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, weight=weight,
            color=color or C["ink"], linespacing=1.35)


def arrow(ax, p0, p1, color=None, lw=1.1, style="-|>", rad=0.0):
    ax.annotate("", xy=p1, xytext=p0,
                arrowprops=dict(arrowstyle=style, color=color or C["muted"], lw=lw,
                                shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))


def blank(ax):
    ax.set_axis_off()


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
TOY_NAMES = list("ABCDEFG")
TOY = np.array([(1, 2), (2, 1), (3, 3), (4, 4), (6, 5), (7, 5), (7, 6)], float)
TOY_START = TOY[[0, 2]]          # customers A and C are the initial prototypes


def rows_data():
    rng = np.random.default_rng(7)
    n = 100
    c1 = rng.multivariate_normal([0, 0], [[6, 0], [0, 0.15]], n)
    c2 = rng.multivariate_normal([0, 2.2], [[6, 0], [0, 0.15]], n)
    return np.vstack([c1, c2]), np.r_[np.zeros(n, int), np.ones(n, int)]


def blobs2_data():
    rng = np.random.default_rng(21)
    c1 = rng.multivariate_normal([0, 0], np.eye(2) * 1.0, 100)
    c2 = rng.multivariate_normal([4, 1], np.eye(2) * 0.4, 100)
    return np.vstack([c1, c2]), np.r_[np.zeros(100, int), np.ones(100, int)]


def blobs3_data():
    rng = np.random.default_rng(3)
    centers = np.array([[2, 2], [7, 3], [4.5, 7]])
    X = np.vstack([rng.normal(c, 0.75, size=(30, 2)) for c in centers])
    return X, np.repeat([0, 1, 2], 30)


def load_iris(dsdir):
    a = np.loadtxt(dsdir / "iris.txt", delimiter=",")
    return a[:, :4], a[:, 4].astype(int) - 1


def load_wdbc(dsdir):
    raw = np.genfromtxt(dsdir / "wdbc.data", delimiter=",", dtype=str)
    y = (raw[:, 1] == "M").astype(int)          # 1 = malignant
    X = raw[:, 2:].astype(float)
    return X, y


# ===========================================================================
# Part 1 - motivation and process
# ===========================================================================
def fig_learning_types():
    fig, ax = plt.subplots(figsize=(8.2, 3.3))
    blank(ax)
    ax.set_xlim(0, 10); ax.set_ylim(0, 4)
    box(ax, (5, 3.4), "Machine learning", 2.6, 0.62, fs=10.5, weight="semibold")
    box(ax, (2.5, 2.0), "Supervised\nexamples come with labels", 3.3, 0.85)
    box(ax, (7.5, 2.0), "Unsupervised\nno labels: find structure", 3.3, 0.85, ec=C["g1"], lw=1.8)
    box(ax, (1.45, 0.55), "Classification\n(predict a category)", 2.2, 0.8)
    box(ax, (3.75, 0.55), "Regression\n(predict a number)", 2.2, 0.8)
    box(ax, (7.5, 0.55), "Clustering\n(discover groups)", 2.4, 0.8, ec=C["g1"], lw=1.8, weight="semibold")
    for p0, p1 in [((5, 3.09), (2.5, 2.43)), ((5, 3.09), (7.5, 2.43)), ((2.5, 1.57), (1.45, 0.96)),
                   ((2.5, 1.57), (3.75, 0.96)), ((7.5, 1.57), (7.5, 0.96))]:
        arrow(ax, p0, p1)
    ax.text(9.9, 3.85, "blue outline = topic of this guide", ha="right", fontsize=8, color=C["ink2"])
    save(fig, "fig01_learning_types")


def fig_supervised_vs_unsupervised():
    rng = np.random.default_rng(11)
    n = 70
    income = rng.uniform(1.5, 9.5, n)
    spending = np.clip(0.62 * income + rng.normal(0.7, 1.25, n), 0.3, None)
    defaulter = spending > 0.8 * income + 0.6
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharex=True, sharey=True)
    ax = axes[0]
    ax.scatter(income[~defaulter], spending[~defaulter], s=46, c=C["g1"], marker="o",
               edgecolors="white", linewidths=0.8, label="Good payer", zorder=3)
    ax.scatter(income[defaulter], spending[defaulter], s=52, c=C["g2"], marker="^",
               edgecolors="white", linewidths=0.8, label="Defaulter", zorder=3)
    xs = np.linspace(1, 10, 10)
    ax.plot(xs, 0.8 * xs + 0.6, color=C["ink"], lw=1.4, zorder=2)
    ax.text(9.6, 0.8 * 9.6 + 0.85, "learned rule", ha="right", fontsize=8.5, color=C["ink"])
    ax.set_title("Supervised: each customer has a label\n(learn a rule that predicts it)")
    ax.legend(loc="upper left")
    ax = axes[1]
    X = np.column_stack([income, spending])
    res = best_of(kmeans, X, 3, n_starts=20, seed=1)
    order = np.argsort(res["Y"][:, 0])               # number the groups from left to right
    ax.scatter(income, spending, s=40, c=C["muted"], edgecolors="white", linewidths=0.8, zorder=3)
    for i, g in enumerate(order):
        P = X[res["labels"] == g]
        hull = ConvexHull(P)
        poly = P[np.r_[hull.vertices, hull.vertices[0]]]
        ax.fill(poly[:, 0], poly[:, 1], color=C["ink2"], alpha=0.06, zorder=1)
        ax.plot(poly[:, 0], poly[:, 1], color=C["ink2"], lw=1.0, zorder=2)
        cx, cy = P.mean(0)
        ax.text(cx, cy + 0.15, f"Group {i + 1}", ha="center", va="center", fontsize=9, weight="semibold",
                color=C["ink"], zorder=4,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.set_title("Unsupervised: the same customers, without labels\n(discover groups of similar customers)")
    for a in axes:
        a.set_xlabel("Monthly income (thousands)")
        a.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("Monthly spending (thousands)")
    save(fig, "fig02_supervised_vs_unsupervised")


def fig_many_groupings():
    objs = [(col, shp, size) for col in (0, 1) for shp in ("o", "s") for size in (1, 0)]
    crit = [("By color", lambda o: o[0]), ("By shape", lambda o: 0 if o[1] == "o" else 1),
            ("By size", lambda o: 0 if o[2] == 1 else 1)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (title, f) in zip(axes, crit):
        blank(ax)
        ax.set_xlim(0, 10); ax.set_ylim(0, 5.4)
        for g, x0 in ((0, 0.4), (1, 5.2)):
            ax.add_patch(FancyBboxPatch((x0, 0.3), 4.4, 4.2, boxstyle="round,pad=0.02,rounding_size=0.3",
                                        fc=C["neutral"], ec=C["axis"], lw=1.0))
            ax.text(x0 + 2.2, 4.85, f"Group {g + 1}", ha="center", fontsize=9.5, color=C["ink2"])
            members = [o for o in objs if f(o) == g]
            for idx, (col, shp, size) in enumerate(members):
                cx = x0 + 1.1 + (idx % 2) * 2.2
                cy = 3.25 - (idx // 2) * 1.9
                ax.scatter(cx, cy, s=520 if size else 170, marker=shp, c=GROUP[col],
                           edgecolors="white", linewidths=1.2)
        ax.set_title(title, loc="center")
    fig.suptitle("The same eight objects, three valid groupings: the criterion decides",
                 fontsize=11, weight="semibold", color=C["ink"], y=1.02)
    save(fig, "fig03_many_groupings")


def fig_process():
    steps = [("1  Variable\nselection", "Which variables\ndescribe the objects?"),
             ("2  Proximity\nmeasure", "How similar are\ntwo objects?"),
             ("3  Clustering\ncriterion", "What is a good group?\n(objective function J)"),
             ("4  Clustering\nalgorithm", "How to find\nthe groups?"),
             ("5  Validation", "Do the groups\nmake sense?"),
             ("6  Interpretation", "What do the groups\nmean?")]
    fig, ax = plt.subplots(figsize=(12, 3.0))
    blank(ax)
    ax.set_xlim(0, 12); ax.set_ylim(0.35, 3.75)
    xs = np.linspace(1.0, 11.0, 6)
    for i, (x, (t, d)) in enumerate(zip(xs, steps)):
        box(ax, (x, 2.0), t, 1.75, 0.95, ec=C["g1"] if i in (1, 2, 3) else C["axis"],
            lw=1.6 if i in (1, 2, 3) else 1.0, weight="semibold", fs=9.5)
        ax.text(x, 0.95, d, ha="center", va="center", fontsize=8.5, color=C["ink2"], linespacing=1.3)
        if i < 5:
            arrow(ax, (x + 0.9, 2.0), (xs[i + 1] - 0.9, 2.0))
    arrow(ax, (xs[4], 2.5), (xs[0], 2.5), rad=0.14, color=C["muted"])
    ax.text((xs[0] + xs[4]) / 2, 3.45, "bad result? go back and revise",
            ha="center", fontsize=8.5, color=C["ink2"])
    ax.text(11.9, 3.6, "blue outline = steps detailed in this guide", ha="right", fontsize=8, color=C["ink2"])
    save(fig, "fig04_clustering_process")


def fig_feature_selection(iris_X, iris_y):
    names = ["Iris setosa", "Iris versicolor", "Iris virginica"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))
    for ax, (a, b, ttl) in zip(axes, [(0, 1, "Sepal length x width: the species overlap"),
                                        (2, 3, "Petal length x width: the species separate")]):
        for c in range(3):
            sel = iris_y == c
            ax.scatter(iris_X[sel, a], iris_X[sel, b], s=34, c=GROUP[c], marker=MARK[c],
                       edgecolors="white", linewidths=0.7, label=names[c], zorder=3)
        ax.set_title(ttl)
    axes[0].set_xlabel("Sepal length (cm)"); axes[0].set_ylabel("Sepal width (cm)")
    axes[1].set_xlabel("Petal length (cm)"); axes[1].set_ylabel("Petal width (cm)")
    axes[1].legend(loc="upper left")
    for a in axes:
        a.set_aspect("equal", adjustable="box")      # centimetres on both axes: drawn to scale
    save(fig, "fig05_feature_selection_iris")


def fig_normalization():
    P = np.array([[2, 1500], [3, 2200], [8, 2000], [7, 3000]], float)
    names = ["A", "B", "C", "D"]
    lo, hi = P.min(0), P.max(0)
    Z = (P - lo) / (hi - lo)
    d_raw = [np.linalg.norm(P[0] - P[1]), np.linalg.norm(P[0] - P[2])]
    d_nrm = [np.linalg.norm(Z[0] - Z[1]), np.linalg.norm(Z[0] - Z[2])]
    note("## Normalization example (lecture)")
    note(md_table(["Object", "children", "income", "children (min-max)", "income (min-max)"],
                  [[n, int(p[0]), int(p[1]), fmt(z[0], 4), fmt(z[1], 4)] for n, p, z in zip(names, P, Z)]))
    note(f"raw: d(A,B)={d_raw[0]:.4f} d(A,C)={d_raw[1]:.4f}; normalized: d(A,B)={d_nrm[0]:.4f} "
         f"d(A,C)={d_nrm[1]:.4f}; normalized squared: {d_nrm[0]**2:.4f}, {d_nrm[1]**2:.4f}")
    note()
    # Both panels are drawn to scale (one unit on x = one unit on y), which is how a distance sees them.
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.0))
    for ax, Q, d, ttl in [(axes[0], P, d_raw, "Raw values, to scale"),
                          (axes[1], Z, d_nrm, "Normalized (min-max), to scale")]:
        for (j, col, lab) in ((1, C["g1"], "A,B"), (2, C["g2"], "A,C")):
            ax.plot(Q[[0, j], 0], Q[[0, j], 1], color=col, lw=2.2, zorder=2, label=f"d({lab}) = {d[j - 1]:.2f}")
        ax.scatter(Q[:, 0], Q[:, 1], s=70, c=C["ink2"], edgecolors="white", linewidths=1, zorder=3)
        ax.set_aspect("equal")
        ax.set_title(ttl)
    axes[0].legend(loc="upper right", bbox_to_anchor=(1.0, 0.80))
    axes[1].legend(loc="lower right")
    for n, q in zip(names, P):
        axes[0].annotate(f"{n} ({int(q[0])} children)", q, xytext=(9, -3), textcoords="offset points", fontsize=9.5,
                         weight="semibold")
    for n, q in zip(names, Z):
        axes[1].annotate(n, q, xytext=(-12, 5), textcoords="offset points", fontsize=10, weight="semibold")
    axes[0].set_xlim(-560, 560); axes[0].set_ylim(1350, 3150)
    axes[0].set_xticks([-500, 0, 500])
    axes[0].text(-540, 3060, "One child is worth\nthe same as one\nunit of income.\nThe people differ\nby up to 6 children\n"
                 "but by up to 1500\nin income: the points\nline up vertically\nand income alone decides.",
                 fontsize=8.5, color=C["ink2"], va="top")
    axes[1].set_xlim(-0.12, 1.12); axes[1].set_ylim(-0.12, 1.12)
    axes[0].set_xlabel("Number of children"); axes[0].set_ylabel("Income")
    axes[1].set_xlabel("Number of children (0 to 1)"); axes[1].set_ylabel("Income (0 to 1)")
    save(fig, "fig06_normalization")


def fig_criterion():
    rng = np.random.default_rng(4)
    xs = np.tile(np.arange(6, dtype=float), 2)
    ys = np.repeat([0.0, 1.6], 6)
    X = np.column_stack([xs, ys]) + rng.normal(0, 0.06, (12, 2))
    km = best_of(kmeans, X, 2, n_starts=20)
    rows = (ys > 0.8).astype(int)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 2.9), sharey=True)
    axes[0].scatter(X[:, 0], X[:, 1], s=70, c=C["ink2"], edgecolors="white", linewidths=1, zorder=3)
    axes[0].set_title("Original data")
    for ax, lab, ttl in [(axes[1], km["labels"], "Groups with the same variability"),
                         (axes[2], rows, "Groups with different variabilities")]:
        lab = lab if lab[0] == 0 else 1 - lab
        scatter_groups(ax, X, lab, s=70)
        for i in range(2):
            P = X[lab == i]
            cov = np.cov(P.T, bias=True) + np.eye(2) * 0.02
            cov_ellipse(ax, P.mean(0), cov, nstd=2.1, ec=GROUP[i], lw=1.6)
        ax.set_title(ttl)
    for ax in axes:
        ax.set_xlim(-1.5, 6.5); ax.set_ylim(-1.2, 2.8); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.add_patch(FancyBboxPatch((-1.4, -1.1), 7.8, 3.8, boxstyle="round,pad=0,rounding_size=0.25",
                                    fc="none", ec=C["grid"], lw=1.0))
    save(fig, "fig07_criterion_variability")


def fig_algorithm_families():
    fig, ax = plt.subplots(figsize=(10, 3.9))
    blank(ax)
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.3)
    box(ax, (5, 3.85), "Partitional clustering\nthe objects are split into k groups", 3.6, 0.72,
        weight="semibold")
    box(ax, (2.0, 2.45), "Hard\neach object in exactly one group", 3.2, 0.72)
    box(ax, (6.9, 2.45), "Soft\nan object can be split among groups", 3.6, 0.72)
    box(ax, (2.0, 0.75), "K-means", 1.8, 0.6, ec=C["g1"], lw=1.8, weight="semibold")
    box(ax, (4.75, 0.75), "Probabilistic\nEM, Gaussian mixtures", 2.2, 0.8)
    box(ax, (6.95, 0.75), "Possibilistic\nPCM", 1.8, 0.8)
    box(ax, (9.0, 0.75), "Fuzzy\nFCM, GK, MFCM", 1.9, 0.8, ec=C["g1"], lw=1.8, weight="semibold")
    for p0, p1 in [((5, 3.49), (2.0, 2.81)), ((5, 3.49), (6.9, 2.81)), ((2.0, 2.09), (2.0, 1.05)),
                   ((6.9, 2.09), (4.75, 1.15)), ((6.9, 2.09), (6.95, 1.15)), ((6.9, 2.09), (9.0, 1.15))]:
        arrow(ax, p0, p1)
    ax.text(10, 0.0, "blue outline = covered in this guide", ha="right", fontsize=8, color=C["ink2"])
    save(fig, "fig08_algorithm_families")


# ===========================================================================
# Part 2 - K-means
# ===========================================================================
def toy_axes(ax):
    ax.set_xlim(0, 8.2); ax.set_ylim(0, 7.2); ax.set_aspect("equal")
    ax.set_xlabel("Visits per month"); ax.set_ylabel("Spending (hundreds)")


def label_toy(ax, X=TOY, dx=-0.08, dy=0.22):
    for n, p in zip(TOY_NAMES, X):
        ax.text(p[0] + dx, p[1] + dy, n, fontsize=9.5, weight="semibold", color=C["ink"], ha="right",
                zorder=7)


def fig_kmeans_toy():
    km = kmeans(TOY, TOY_START)
    note("## K-means on the 7 customers (start: A and C)")
    for h in km["history"]:
        rows = [[n, fmt(d[0], 2), fmt(d[1], 2), int(l) + 1] for n, d, l in zip(TOY_NAMES, h["D"], h["labels"])]
        note(f"### iteration {h['t']}: prototypes before = {h['Y_before'].round(4).tolist()}")
        note(md_table(["Customer", "d to y1", "d to y2", "group"], rows))
        note(f"new prototypes = {h['Y'].round(4).tolist()}, J = {h['J']:.4f}")
        note()
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3), sharey=True)
    for ax, h in zip(axes, km["history"]):
        bisector(ax, *h["Y_before"], (0, 8.2), color=C["muted"], lw=1.0, zorder=1)
        scatter_groups(ax, TOY, h["labels"], s=80)
        label_toy(ax)
        prototypes(ax, h["Y_before"], filled=False)
        prototypes(ax, h["Y"], filled=True)
        for a, b in zip(h["Y_before"], h["Y"]):
            if np.linalg.norm(a - b) > 1e-9:
                arrow(ax, a, b, color=C["ink"], lw=1.3)
        toy_axes(ax)
        moved = "" if h["t"] == 1 else ("  (C changed group)" if h["t"] == 2 else "  (nothing changed: stop)")
        ax.set_title(f"Iteration {h['t']}: J = {h['J']:.2f}{moved}")
        if h["t"] > 1:
            ax.set_ylabel("")
    h = axes[0]
    h.scatter([], [], marker="X", s=120, facecolors="white", edgecolors=C["ink2"], label="prototype before")
    h.scatter([], [], marker="X", s=120, c=C["ink2"], label="prototype after")
    h.legend(loc="upper left", ncol=1)
    save(fig, "fig09_kmeans_toy_iterations")
    return km


def fig_kmeans_blobs():
    X, _ = blobs3_data()
    start = [2, 9, 40]
    km = kmeans(X, X[start])
    note("## K-means step by step on 3 clouds (90 points)")
    note("J per iteration: " + ", ".join(f"{h['J']:.1f}" for h in km["history"]))
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.9), sharex=True, sharey=True)
    axes = axes.ravel()
    ax = axes[0]
    ax.scatter(X[:, 0], X[:, 1], s=22, c=C["muted"], edgecolors="white", linewidths=0.5)
    prototypes(ax, X[start], filled=True, s=150)
    ax.set_title("Start: 3 objects drawn at random\nbecome the prototypes")
    for ax, h in zip(axes[1:], km["history"]):
        scatter_groups(ax, X, h["labels"], s=22)
        prototypes(ax, h["Y_before"], filled=False, s=130)
        prototypes(ax, h["Y"], filled=True, s=150)
        for a, b in zip(h["Y_before"], h["Y"]):
            if np.linalg.norm(a - b) > 1e-6:
                arrow(ax, a, b, color=C["ink"], lw=1.2)
        last = h["t"] == len(km["history"])
        ax.set_title(f"Iteration {h['t']}: J = {h['J']:.1f}" + ("\nnothing changed: stop" if last else "\nassign, then update"))
    for ax in axes:
        ax.set_aspect("equal"); ax.set_xlim(-0.5, 9.5); ax.set_ylim(-0.5, 9.5)
    save(fig, "fig10_kmeans_blobs_steps")
    return X


def fig_kmeans_local_minima(X):
    good = kmeans(X, X[[2, 9, 40]])
    bad = kmeans(X, X[[0, 5, 31]])
    note(f"local minima: good J={good['J']:.1f} ({good['iterations']} it), bad J={bad['J']:.1f} ({bad['iterations']} it)")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4), sharey=True)
    for ax, r, s, ttl in [(axes[0], good, [2, 9, 40], f"Start 1: J = {good['J']:.1f} (the best partition)"),
                          (axes[1], bad, [0, 5, 31], f"Start 2: J = {bad['J']:.1f} (stuck in a local minimum)")]:
        scatter_groups(ax, X, r["labels"], s=24)
        prototypes(ax, X[s], filled=False, s=120)
        prototypes(ax, r["Y"], filled=True, s=150)
        ax.set_title(ttl)
        ax.set_aspect("equal"); ax.set_xlim(-0.5, 9.5); ax.set_ylim(-0.5, 9.5)
    axes[0].scatter([], [], marker="X", s=100, facecolors="white", edgecolors=C["ink2"], label="initial prototype")
    axes[0].scatter([], [], marker="X", s=100, c=C["ink2"], label="final prototype")
    axes[0].legend(loc="upper left")
    save(fig, "fig11_kmeans_local_minima")


def fig_elbow(X):
    ks = range(1, 9)
    Js = [best_of(kmeans, X, k, n_starts=20, seed=5)["J"] for k in ks]
    note("elbow J(k): " + ", ".join(f"k={k}: {j:.1f}" for k, j in zip(ks, Js)))
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(list(ks), Js, color=C["g1"], lw=2, marker="o", ms=7, mec="white", mew=1.2, zorder=3)
    ax.annotate("elbow: k = 3", (3, Js[2]), xytext=(4.2, Js[1] * 0.75), fontsize=9.5, color=C["ink"],
                arrowprops=dict(arrowstyle="-", color=C["muted"], lw=1))
    ax.set_xlabel("Number of groups k"); ax.set_ylabel("Best J (smaller = more compact)")
    ax.set_title("J always falls as k grows; look for the bend")
    save(fig, "fig12_kmeans_elbow")


def fig_hard_boundary(km):
    y1, y2 = km["Y"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw=dict(width_ratios=[1, 1.15]))
    ax = axes[0]
    bisector(ax, y1, y2, (0, 8.2), color=C["ink"], lw=1.2, zorder=1)
    scatter_groups(ax, TOY, km["labels"], s=80)
    label_toy(ax)
    prototypes(ax, km["Y"])
    ax.scatter(*TOY[2:4].T, s=330, facecolors="none", edgecolors=C["ink"], lw=1.3, zorder=2)
    ax.plot(TOY[2:4, 0], TOY[2:4, 1], color=C["ink"], lw=1.0, zorder=1)
    ax.text(3.0, 3.75, "distance 1.41", ha="right", fontsize=9, color=C["ink"], weight="semibold")
    ax.text(6.72, 0.15, "boundary", ha="left", fontsize=8.5, color=C["ink2"])
    toy_axes(ax)
    ax.set_title("Final K-means partition: the neighbors C and D are split")
    ax = axes[1]
    s = np.linspace(-0.25, 1.25, 600)
    L2 = np.sum((y2 - y1) ** 2)
    d1, d2 = s ** 2 * L2, (1 - s) ** 2 * L2
    u_fcm = d2 / (d1 + d2)
    u_km = (s < 0.5).astype(float)
    ax.plot(s, u_km, color=C["ink"], lw=2, label="K-means (hard): 1 or 0", drawstyle="steps-mid")
    ax.plot(s, u_fcm, color=C["fcm"], lw=2, label="Fuzzy (m = 2): a degree")
    sD = ((TOY[3] - y1) @ (y2 - y1)) / L2
    dD = squared_euclidean(TOY[3:4], km["Y"])[0]
    uD = dD[1] / dD.sum()
    ax.scatter([sD], [uD], s=60, c=C["fcm"], edgecolors="white", zorder=4)
    ax.annotate(f"D: fuzzy membership {uD:.2f}\n(hard: 0)", (sD, uD), xytext=(0.66, 0.6), fontsize=9,
                arrowprops=dict(arrowstyle="-", color=C["muted"], lw=1))
    ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["at y1", "middle", "at y2"])
    ax.set_xlabel("Position of an object on the line from y1 to y2")
    ax.set_ylabel("Membership in group 1")
    ax.set_title("A small step flips the hard label; the degree changes gradually")
    ax.legend(loc="upper right")
    save(fig, "fig13_hard_boundary_problem")
    note(f"D distances to final K-means prototypes: {dD.tolist()}, fuzzy u1 = {uD:.4f}; projection s = {sD:.3f}")


# ===========================================================================
# Part 3 - the bridge
# ===========================================================================
def fig_why_m():
    u = np.linspace(0, 1, 401)
    ms = [1.0, 1.5, 2.0, 3.0]
    cols = RAMP[1:]
    note("## Why m: one object, d1 = 1, d2 = 4")
    rows = []
    for uu in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
        rows.append([fmt(uu, 1)] + [fmt(uu ** m * 1 + (1 - uu) ** m * 4, 3) for m in ms])
    note(md_table(["u1"] + [f"J (m={m:g})" for m in ms], rows))
    best_u = {}
    for m in (1.5, 2.0, 3.0, 5.0):
        best_u[m] = 1.0 / (1.0 + (1.0 / 4.0) ** (1.0 / (m - 1.0)))
    note("best u1: " + ", ".join(f"m={m:g}: {v:.4f}" for m, v in best_u.items()))
    note()
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    for m, col in zip(ms, cols):
        J = u ** m * 1 + (1 - u) ** m * 4
        ub = 1.0 if m == 1 else 1.0 / (1.0 + 0.25 ** (1.0 / (m - 1.0)))
        Jb = ub ** m + 4 * (1 - ub) ** m
        ax.plot(u, J, color=col, lw=2.2, zorder=3,
                label=f"m = {m:g}:  minimum at u1 = {ub:.2f}  (J = {Jb:.2f})")
        ax.scatter([ub], [Jb], s=60, c=col, edgecolors="white", linewidths=1.2, zorder=4)
    ax.legend(loc="upper right", title="dots = lowest-cost membership", title_fontsize=8.5)
    ax.set_xlabel("Membership of the object in group 1  (u1; the rest, 1 - u1, goes to group 2)")
    ax.set_ylabel("Its cost J")
    ax.set_title("With m = 1 all or nothing is cheapest; with m > 1 splitting is")
    ax.set_ylim(0, 4.2)
    save(fig, "fig14_why_m")


def fig_m_effect():
    x = np.linspace(-3, 13, 801)
    d1, d2 = x ** 2 + 1e-12, (x - 10) ** 2 + 1e-12
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.plot(x, (x < 5).astype(float), color=C["ink"], lw=2, drawstyle="steps-mid", label="K-means (hard)")
    ms = [1.1, 1.5, 2, 3, 5]
    for m, col in zip(ms, RAMP):
        u = 1 / (1 + (d1 / d2) ** (1 / (m - 1)))
        ax.plot(x, u, color=col, lw=2, label=f"m = {m:g}")
    ax.axvline(0, color=C["axis"], lw=1); ax.axvline(10, color=C["axis"], lw=1)
    ax.text(0, 1.06, "prototype y1", ha="center", fontsize=8.5, color=C["ink2"])
    ax.text(10, 1.06, "prototype y2", ha="center", fontsize=8.5, color=C["ink2"])
    ax.set_ylim(-0.05, 1.12)
    ax.set_xlabel("Position of the object on a line")
    ax.set_ylabel("Membership in group 1")
    ax.set_title("The fuzzifier m: m near 1 acts like K-means; a large m leaves everyone at 50/50")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "fig15_m_effect")


# ===========================================================================
# Part 4 - FCM
# ===========================================================================
def pie(ax, center, fracs, r, colors=(C["g1"], C["g2"]), zorder=4):
    start = 90.0
    for f, col in zip(fracs, colors):
        if f <= 1e-6:
            continue
        ax.add_patch(Wedge(center, r, start, start + 360 * f, fc=col, ec="white", lw=1.2, zorder=zorder))
        start += 360 * f


def fig_fcm_toy():
    res = fcm(TOY, TOY_START, m=2.0)
    h1 = res["history"][0]
    W = h1["U"] ** 2
    note("## FCM on the 7 customers (m = 2, start A and C, eps = 1e-4)")
    rows = []
    for n, d, u, w in zip(TOY_NAMES, h1["D"], h1["U"], W):
        rows.append([n, fmt(d[0], 0), fmt(d[1], 0), fmt(u[0]), fmt(u[1]), fmt(w[0], 4), fmt(w[1], 4)])
    note(md_table(["Customer", "d1", "d2", "u1", "u2", "u1^2", "u2^2"], rows))
    for i in range(2):
        num = (W[:, i][:, None] * TOY).sum(0)
        note(f"group {i + 1}: sum w = {W[:, i].sum():.4f}; sum w*x = {num.round(4).tolist()}; "
             f"y = {(num / W[:, i].sum()).round(4).tolist()}")
    contrib = (W * h1["D"]).sum(1)
    note("shares of J: " + ", ".join(f"{n}={c:.4f}" for n, c in zip(TOY_NAMES, contrib))
         + f"; J(1) = {h1['J']:.4f}")
    note(md_table(["t", "y1", "y2", "J(t)", "abs(J(t) - J(t-1))"],
                  [[h["t"], f"({h['Y'][0][0]:.3f}, {h['Y'][0][1]:.3f})", f"({h['Y'][1][0]:.3f}, {h['Y'][1][1]:.3f})",
                    fmt(h["J"], 4), "-" if not np.isfinite(h["dJ"]) else f"{h['dJ']:.5f}"] for h in res["history"]]))
    note(md_table(["Customer", "u1", "u2", "group"],
                  [[n, fmt(u[0]), fmt(u[1]), int(u.argmax()) + 1] for n, u in zip(TOY_NAMES, res["U"])]))
    note()

    # --- iteration 1 picture
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    for p, u in zip(TOY, h1["U"]):
        pie(ax, p, u, 0.3)
    label_toy(ax, dx=-0.3, dy=0.3)
    prototypes(ax, h1["Y_before"], filled=False, s=150)
    prototypes(ax, h1["Y"], filled=True, s=170)
    for a, b in zip(h1["Y_before"], h1["Y"]):
        arrow(ax, a, b, color=C["ink"], lw=1.3)
    for i, y in enumerate(h1["Y"]):
        ax.annotate(f"new y{i + 1} = ({y[0]:.2f}, {y[1]:.2f})", y, xytext=(10, -16 if i == 0 else 10),
                    textcoords="offset points", fontsize=9, color=C["ink"], weight="semibold")
    ax.add_patch(Wedge((0.6, 6.7), 0.22, 90, 270, fc=C["g1"], ec="white"))
    ax.add_patch(Wedge((0.6, 6.7), 0.22, 270, 450, fc=C["g2"], ec="white"))
    ax.text(0.95, 6.7, "pie = memberships u1 (blue), u2 (orange)", va="center", fontsize=8.5, color=C["ink2"])
    toy_axes(ax)
    ax.set_title(f"FCM, iteration 1: memberships, then weighted means (J = {h1['J']:.2f})")
    save(fig, "fig16_fcm_toy_iteration1")

    # --- convergence picture
    hist = res["history"]
    traj = [np.array([TOY_START[i]] + [h["Y"][i] for h in hist]) for i in range(2)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    ax = axes[0]
    ax.scatter(*TOY.T, s=60, c=C["muted"], edgecolors="white", zorder=2)
    label_toy(ax)
    for i in range(2):
        ax.plot(*traj[i].T, color=GROUP[i], lw=1.4, marker="o", ms=4, zorder=3)
    prototypes(ax, TOY_START, filled=False, s=120)
    prototypes(ax, res["Y"], filled=True, s=150)
    toy_axes(ax)
    ax.set_title("Path of the prototypes over the iterations")
    t = [h["t"] for h in hist]
    axes[1].plot(t, [h["J"] for h in hist], color=C["fcm"], lw=2, marker="o", ms=5, mec="white")
    axes[1].set_xlabel("Iteration t"); axes[1].set_ylabel("J(t)")
    axes[1].set_title("The criterion never increases")
    dJ = [h["dJ"] for h in hist[1:]]
    axes[2].semilogy(t[1:], dJ, color=C["fcm"], lw=2, marker="o", ms=5, mec="white", zorder=3)
    axes[2].axhline(1e-4, color=C["ink"], lw=1.1)
    axes[2].text(1.8, 1.4e-4, "tolerance  0.0001", fontsize=8.5, color=C["ink"])
    axes[2].annotate(f"below the tolerance:\nstops at t = {t[-1]}", (t[-1], dJ[-1]), xytext=(-110, -6),
                     textcoords="offset points", fontsize=9, va="center",
                     arrowprops=dict(arrowstyle="-", color=C["muted"], lw=1))
    axes[2].set_xlabel("Iteration t"); axes[2].set_ylabel("|J(t) - J(t-1)|  (log scale)")
    axes[2].set_title("Stopping rule")
    for a in axes[1:]:
        a.set_xticks(t)
    save(fig, "fig17_fcm_toy_convergence")
    return res


def stacked_bars(ax, U, names, title):
    y = np.arange(len(names))[::-1]
    ax.barh(y, U[:, 0], color=C["g1"], height=0.62, edgecolor="white", linewidth=2)
    ax.barh(y, U[:, 1], left=U[:, 0], color=C["g2"], height=0.62, edgecolor="white", linewidth=2)
    for yy, u in zip(y, U):
        if u[0] > 0.13:
            ax.text(u[0] / 2, yy, f"{u[0]:.2f}", ha="center", va="center", color="white", fontsize=8.5,
                    weight="semibold")
        if u[1] > 0.13:
            ax.text(u[0] + u[1] / 2, yy, f"{u[1]:.2f}", ha="center", va="center", color="white",
                    fontsize=8.5, weight="semibold")
    ax.set_yticks(y); ax.set_yticklabels(names)
    ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1])
    ax.grid(axis="y", visible=False)
    ax.set_title(title)


def fig_kmeans_vs_fcm(km, fres):
    Uk = np.eye(2)[km["labels"]]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    stacked_bars(axes[0], Uk, TOY_NAMES, "K-means: the membership is 0 or 1")
    stacked_bars(axes[1], fres["U"], TOY_NAMES, "FCM (m = 2): the membership is a degree")
    for ax in axes:
        ax.set_xlabel("Split of the membership: group 1 (blue) | group 2 (orange)")
    save(fig, "fig18_kmeans_vs_fcm_memberships")


def fig_fcm_iris(iris_X, iris_y):
    X = iris_X[:, 2:4]
    res = best_of(fcm, X, 3, n_starts=30)
    res = reorder(res, align(res["U"], iris_y))
    km = best_of(kmeans, X, 3, n_starts=30)
    U = res["U"]
    cert = U.max(1)
    unsure = cert < 0.6
    a_f, a_k = ari(iris_y, res["labels"]), ari(iris_y, km["labels"])
    note(f"## Iris petals, k=3: FCM ARI = {a_f:.3f}, K-means ARI = {a_k:.3f}; flowers with largest membership < 0.6: {unsure.sum()}")
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), sharey=True)
    ax = axes[0]
    scatter_groups(ax, X, res["labels"], s=30)
    prototypes(ax, res["Y"], s=150)
    ax.set_title(f"FCM groups (largest membership)\nagreement with the species: ARI = {a_f:.2f}")
    ax.legend(loc="upper left")
    ax = axes[1]
    sc = ax.scatter(X[:, 0], X[:, 1], c=cert, cmap=SEQ_CMAP, vmin=1 / 3, vmax=1, s=32,
                    edgecolors="white", linewidths=0.6, zorder=3)
    ax.scatter(X[unsure, 0], X[unsure, 1], s=120, facecolors="none", edgecolors=C["ink"], lw=1.1, zorder=4,
               label=f"largest membership < 0.6 ({unsure.sum()} flowers)")
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("Largest membership (certainty)")
    cb.outline.set_visible(False)
    ax.set_title("How sure is FCM about each flower?")
    ax.legend(loc="upper left")
    for a in axes:
        a.set_xlabel("Petal length (cm)")
        a.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("Petal width (cm)")
    save(fig, "fig19_fcm_iris")


# ===========================================================================
# Part 5 - GK
# ===========================================================================
def fig_gk_by_hand():
    G1 = np.array([(0, 2), (4, 2), (2, 3), (2, 1)], float)
    G2 = np.array([(7, 2), (9, 2), (8, 3), (8, 1)], float)
    Q, R = np.array([5.0, 2.0]), np.array([2.0, 4.0])
    c1, c2 = G1.mean(0), G2.mean(0)
    F1 = (G1 - c1).T @ (G1 - c1) / 4
    F2 = (G2 - c2).T @ (G2 - c2) / 4
    A1 = np.linalg.det(F1) ** 0.5 * np.linalg.inv(F1)
    A2 = np.linalg.det(F2) ** 0.5 * np.linalg.inv(F2)
    note("## GK by hand")
    note(f"c1={c1}, c2={c2}, F1={F1.tolist()}, F2={F2.tolist()}, detF1={np.linalg.det(F1):.4f}, "
         f"detF2={np.linalg.det(F2):.4f}, A1={A1.tolist()}, A2={A2.tolist()}")
    for name, P in (("Q", Q), ("R", R)):
        e = [round(float(((P - c) ** 2).sum()), 4) for c in (c1, c2)]
        g = [round(float((P - c1) @ A1 @ (P - c1)), 4), round(float((P - c2) @ A2 @ (P - c2)), 4)]
        note(f"{name}: Euclid d = {e}, u1 = {e[1] / sum(e):.4f}; GK d = {g}, u1 = {g[1] / sum(g):.4f}; "
             f"GK J part = {g[0] * g[1] / sum(g):.4f}")
    note("GK distances of the members of group 1: " + str([round(float((p - c1) @ A1 @ (p - c1)), 4) for p in G1]))
    rot = np.array([(-2, -2), (2, 2), (-1, 1), (1, -1)], float)
    Fr = rot.T @ rot / 4
    Ar = np.linalg.det(Fr) ** 0.5 * np.linalg.inv(Fr)
    note(f"exercise: F = {Fr.tolist()}, det = {np.linalg.det(Fr):.4f}, A = {np.round(Ar, 4).tolist()}, "
         f"d(2,2) = {np.array([2, 2]) @ Ar @ np.array([2, 2]):.4f}, d(-1,1) = {np.array([-1, 1]) @ Ar @ np.array([-1, 1]):.4f}")
    note()

    xx, yy = np.meshgrid(np.linspace(-1.5, 10.5, 400), np.linspace(-1.0, 5.0, 220))
    Gd = np.column_stack([xx.ravel(), yy.ravel()])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.9), sharey=True)
    for ax, mode in zip(axes, ("Euclidean (FCM)", "Adaptive (GK)")):
        if mode.startswith("Euclidean"):
            D = np.column_stack([((Gd - c) ** 2).sum(1) for c in (c1, c2)])
            for c, col in ((c1, C["g1"]), (c2, C["g2"])):
                for r in (1, 2, 3):
                    ax.add_patch(Ellipse(c, 2 * r, 2 * r, fill=False, ec=col, lw=1.0, alpha=0.6))
            uQ, uR = 0.5, 40 / 44
        else:
            D = np.column_stack([adaptive_distance(Gd, c1, A1), adaptive_distance(Gd, c2, A2)])
            for r in (1, 2, 3):
                ax.add_patch(Ellipse(c1, 2 * r * np.sqrt(2), 2 * r / np.sqrt(2), fill=False, ec=C["g1"],
                                     lw=1.0, alpha=0.6))
                ax.add_patch(Ellipse(c2, 2 * r, 2 * r, fill=False, ec=C["g2"], lw=1.0, alpha=0.6))
            uQ, uR = 9 / 13.5, 40 / 48
        U = fuzzy_memberships(D + 1e-12, 2.0)[:, 0].reshape(xx.shape)
        ax.contour(xx, yy, U, levels=[0.5], colors=[C["ink"]], linewidths=1.2)
        ax.scatter(*G1.T, s=70, c=C["g1"], marker="o", edgecolors="white", zorder=4)
        ax.scatter(*G2.T, s=70, c=C["g2"], marker="s", edgecolors="white", zorder=4)
        prototypes(ax, np.array([c1, c2]), s=150)
        q_off = (6, 10) if mode.startswith("Euclidean") else (-4, -19)
        for P, nm, u, off in ((Q, "Q", uQ, q_off), (R, "R", uR, (8, 4))):
            ax.scatter(*P, marker="D", s=60, c=C["ink"], edgecolors="white", zorder=6)
            ax.annotate(f"{nm}: u1 = {u:.2f}", P, xytext=off, textcoords="offset points", fontsize=9.5,
                        weight="semibold", color=C["ink"])
        ax.set_aspect("equal"); ax.set_xlim(-1.5, 10.5); ax.set_ylim(-1.0, 5.0)
        ax.set_title(f"{mode}: curves of distance 1, 4 and 9")
    axes[0].text(5.08, -0.75, "u1 = 0.5", fontsize=8.5, color=C["ink"])
    save(fig, "fig20_gk_by_hand")


def fig_gk_vs_fcm_rows():
    X, y = rows_data()
    f = best_of(fcm, X, 2, n_starts=30)
    g = best_of(gk, X, 2, n_starts=30)
    f = reorder(f, align(f["U"], y)); g = reorder(g, align(g["U"], y))
    note(f"## Parallel rows: FCM ARI = {ari(y, f['labels']):.3f}, GK ARI = {ari(y, g['labels']):.3f}")
    note(f"GK covariances: {[F.round(3).tolist() for F in g['F']]}; dets {[round(float(np.linalg.det(F)), 4) for F in g['F']]}")
    xx, yy = np.meshgrid(np.linspace(-8.5, 8.5, 300), np.linspace(-1.6, 3.8, 160))
    Gd = np.column_stack([xx.ravel(), yy.ravel()])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.6), sharey=True)
    for ax, (name, r) in zip(axes, (("FCM", f), ("GK", g))):
        U = membership_on_grid(name, r, Gd)[:, 0].reshape(xx.shape)
        ax.contour(xx, yy, U, levels=[0.5], colors=[C["ink"]], linewidths=1.2)
        scatter_groups(ax, X, r["labels"], s=18)
        prototypes(ax, r["Y"], s=150)
        if name == "GK":
            for i in range(2):
                cov_ellipse(ax, r["Y"][i], r["F"][i], nstd=2.0, ec=GROUP[i], lw=1.6)
        ax.set_title(f"{name}: agreement with the two rows, ARI = {ari(y, r['labels']):.2f}")
        ax.set_xlim(-8.5, 8.5); ax.set_ylim(-1.6, 3.8)
        ax.set_aspect("equal", adjustable="box")
    axes[0].legend(loc="upper left", ncol=2)
    save(fig, "fig21_gk_vs_fcm_rows")
    return X, y, f, g


# ===========================================================================
# Part 6 - MFCM
# ===========================================================================
def fig_mfcm_toy():
    res = mfcm(TOY, TOY_START, m=2.0)
    h1 = res["history"][0]
    note("## MFCM on the 7 customers (m = 2, start A and C)")
    rows = []
    for n, d, u in zip(TOY_NAMES, h1["Dv"], h1["Uv"]):
        rows.append([n] + [fmt(v, 0) for v in d.ravel()] + [fmt(v, 4) for v in u.ravel()]
                    + [fmt(u[0].sum(), 3), fmt(u[1].sum(), 3)])
    note(md_table(["Customer", "d11", "d12", "d21", "d22", "u11", "u12", "u21", "u22", "u1", "u2"], rows))
    W = h1["Uv"] ** 2
    for i in range(2):
        for v, vname in enumerate(("visits", "spending")):
            w = W[:, i, v]
            note(f"y[{i + 1}][{vname}]: sum w = {w.sum():.5f}, sum w*x = {(w * TOY[:, v]).sum():.5f}, "
                 f"value = {(w * TOY[:, v]).sum() / w.sum():.4f}; weights = {w.round(4).tolist()}")
    note(f"J(1) = {h1['J']:.4f}")
    note(md_table(["t", "y1", "y2", "J(t)", "abs(J(t) - J(t-1))"],
                  [[h["t"], f"({h['Y'][0][0]:.3f}, {h['Y'][0][1]:.3f})", f"({h['Y'][1][0]:.3f}, {h['Y'][1][1]:.3f})",
                    fmt(h["J"], 4), "-" if not np.isfinite(h["dJ"]) else f"{h['dJ']:.5f}"] for h in res["history"]]))
    note(md_table(["Customer", "u11", "u12", "u21", "u22", "u1", "u2"],
                  [[n] + [fmt(v, 3) for v in u.ravel()] + [fmt(u[0].sum(), 3), fmt(u[1].sum(), 3)]
                   for n, u in zip(TOY_NAMES, res["Uv"])]))
    rel = share_matrix(res["Uv"])
    sums = res["Uv"].sum(axis=0)
    note(f"relevance r_iv (rows = groups, cols = visits, spending): {rel.round(3).tolist()}; "
         f"column sums of u_ijv: {sums.round(3).tolist()}")
    w_, pi_ = votes(res["Uv"])
    for n, j in zip(TOY_NAMES, range(len(TOY))):
        note(f"{n}: weight of visits/spending w = {w_[j].round(3).tolist()}; votes (rows = group 1, 2; "
             f"cols = visits, spending) = {pi_[j].round(3).tolist()}")
    note(f"toy vote matrix V = {vote_matrix(res['Uv']).round(3).tolist()}")
    h1u = res["history"][0]["Uv"]
    w1, p1 = votes(h1u)
    note(f"iteration 1, customer D: w = {w1[3].round(3).tolist()}, votes = {p1[3].round(3).tolist()}")
    lab = res["U"].argmax(1)
    for n, u, l in zip(TOY_NAMES, res["Uv"], lab):
        note(f"{n}: group {l + 1}, share of visits/spending in its membership = "
             f"{(u[l] / u[l].sum()).round(3).tolist()}")
    note(f"final prototypes: {res['Y'].round(3).tolist()}")
    note()

    cols = ["group 1\nvisits", "group 1\nspending", "group 2\nvisits", "group 2\nspending", "group 1\n(sum)",
            "group 2\n(sum)"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))
    for ax, Uv, ttl in ((axes[0], h1["Uv"], "Iteration 1 (start: A and C)"),
                        (axes[1], res["Uv"], f"After convergence (t = {res['iterations']})")):
        M = np.column_stack([Uv.reshape(len(TOY), 4), Uv.sum(2)])
        Mshow = np.column_stack([M[:, :4], np.full((len(TOY), 1), np.nan), M[:, 4:]])
        ax.imshow(Mshow, cmap=SEQ_CMAP, vmin=0, vmax=1, aspect="auto")
        for (r, c), v in np.ndenumerate(Mshow):
            if np.isnan(v):
                continue
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                    color="white" if v > 0.55 else C["ink"])
        ax.set_xticks([0, 1, 2, 3, 5, 6]); ax.set_xticklabels(cols, fontsize=8.3)
        ax.set_yticks(range(len(TOY))); ax.set_yticklabels(TOY_NAMES)
        ax.tick_params(length=0)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(ttl)
    save(fig, "fig22_mfcm_toy_memberships")
    return res


# ===========================================================================
# Part 7 - comparisons
# ===========================================================================
def fig_compare_toy(km, fres, mres):
    gres = gk(TOY, TOY_START, m=2.0)
    note("## Comparison on the 7 customers (membership in group 1, the group of A)")
    out = {}
    for name, r in (("FCM", fres), ("GK", gres), ("MFCM", mres)):
        U = r["U"] if r["U"][0, 0] >= 0.5 else r["U"][:, ::-1]
        out[name] = U[:, 0]
    out["K-means"] = (km["labels"] == km["labels"][0]).astype(float)
    note(md_table(["Customer", "K-means", "FCM", "GK", "MFCM"],
                  [[n, fmt(out["K-means"][j], 0), fmt(out["FCM"][j]), fmt(out["GK"][j]), fmt(out["MFCM"][j])]
                   for j, n in enumerate(TOY_NAMES)]))
    note(f"GK final covariances: {[F.round(4).tolist() for F in gres['F']]}, J = {gres['J']:.4f}, it = {gres['iterations']}")
    note()
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    y = np.arange(len(TOY_NAMES))[::-1]
    ax.axvline(0.5, color=C["axis"], lw=1)
    ax.scatter(out["K-means"], y + 0.24, marker="|", s=260, c=C["ink"], linewidths=2.2, label="K-means", zorder=3)
    for k, (name, off) in enumerate((("FCM", 0.08), ("GK", -0.08), ("MFCM", -0.24))):
        ax.scatter(out[name], y + off, marker=METHOD_MARK[name], s=58, c=METHOD_COLOR[name],
                   edgecolors="white", linewidths=0.8, label=name, zorder=4)
    ax.set_yticks(y); ax.set_yticklabels(TOY_NAMES)
    ax.set_xlim(-0.04, 1.04)
    ax.set_xlabel("Membership in group 1 (the group of A, B, C)")
    ax.set_title("Seven customers, four answers")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.07), ncol=4)
    save(fig, "fig23_comparison_toy")


def fig_compare_maps():
    datasets = [("Parallel rows", *rows_data()), ("Round groups", *blobs2_data())]
    methods = (("FCM", fcm), ("GK", gk), ("MFCM", mfcm))
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
    results = {}
    note("## Synthetic comparison (best of 30 starts, m = 2)")
    for r_i, (dname, X, y) in enumerate(datasets):
        pad = 0.12 * (X.max(0) - X.min(0))
        lo, hi = X.min(0) - pad, X.max(0) + pad
        xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], 320), np.linspace(lo[1], hi[1], 220))
        Gd = np.column_stack([xx.ravel(), yy.ravel()])
        for c_i, (mname, fn) in enumerate(methods):
            r = best_of(fn, X, 2, n_starts=30)
            r = reorder(r, align(r["U"], y))
            results[(r_i, mname)] = r
            a = ari(y, r["labels"])
            fr = fuzzy_rand(r["U"], y)
            note(f"{dname} | {mname}: ARI = {a:.3f}, FR = {fr:.3f}, J = {r['J']:.3f}, "
                 f"prototypes = {r['Y'].round(3).tolist()}")
            ax = axes[r_i, c_i]
            U = membership_on_grid(mname, r, Gd)[:, 0].reshape(xx.shape)
            cf = ax.contourf(xx, yy, U, levels=np.linspace(0, 1, 11), cmap=MEMB_CMAP, alpha=0.6)
            ax.contour(xx, yy, U, levels=[0.5], colors=[C["ink"]], linewidths=1.1)
            scatter_groups(ax, X, r["labels"], s=14)
            prototypes(ax, r["Y"], s=130)
            ax.set_title(f"{mname}  (ARI = {a:.2f}, FR = {fr:.2f})")
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
            ax.set_aspect("equal", adjustable="box")
            if c_i == 0:
                ax.set_ylabel(dname, fontsize=10, color=C["ink"], weight="semibold")
    cb = fig.colorbar(cf, ax=axes.ravel().tolist(), shrink=0.6, pad=0.015)
    cb.set_label("Membership in group 1  (blue = 1, gray = 0.5, orange = 0)")
    cb.outline.set_visible(False)
    for r_i, (dname, X, y) in enumerate(datasets):
        note(f"{dname}: FR of the uniform answer (all memberships 1/2) = {fr_uniform(y, 2):.3f}")
    note()
    save(fig, "fig24_comparison_maps_synthetic")
    return datasets, results


def fig_compare_profiles(datasets, results):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))
    # (a) vertical line x = -3 through the parallel rows
    X, y = datasets[0][1], datasets[0][2]
    ys = np.linspace(-1.2, 3.4, 500)
    G = np.column_stack([np.full_like(ys, -3.0), ys])
    ax = axes[0]
    for band in (X[y == 0, 1], X[y == 1, 1]):
        ax.axvspan(*np.percentile(band, [10, 90]), color=C["neutral"], zorder=0)
    for mname in ("FCM", "GK", "MFCM"):
        U = membership_on_grid(mname, results[(0, mname)], G)[:, 0]
        ax.plot(ys, U, color=METHOD_COLOR[mname], lw=2, label=mname)
    ax.text(np.median(X[y == 0, 1]), 1.04, "lower group", ha="center", fontsize=8.5, color=C["ink2"])
    ax.text(np.median(X[y == 1, 1]), 1.04, "upper group", ha="center", fontsize=8.5, color=C["ink2"])
    ax.set_xlabel("Height along the vertical line x = -3")
    ax.set_ylabel("Membership in group 1 (lower group)")
    ax.set_title("Parallel groups: climbing through the two rows")
    ax.set_ylim(-0.05, 1.12)
    ax.legend(loc="center right")
    # (b) line through the two blob centres
    X, y = datasets[1][1], datasets[1][2]
    a, b = X[y == 0].mean(0), X[y == 1].mean(0)
    s = np.linspace(-0.6, 1.6, 500)
    G = a + s[:, None] * (b - a)
    ax = axes[1]
    for mname in ("FCM", "GK", "MFCM"):
        U = membership_on_grid(mname, results[(1, mname)], G)[:, 0]
        ax.plot(s, U, color=METHOD_COLOR[mname], lw=2, label=mname)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["center of group 1", "center of group 2"])
    ax.set_xlabel("Position on the line joining the two centers")
    ax.set_title("Round groups: from one center to the other")
    ax.set_ylim(-0.05, 1.12)
    ax.legend(loc="upper right")
    save(fig, "fig25_comparison_profiles")


def fig_iris_two_groups(iris_X, iris_y):
    sel = iris_y > 0
    X, y = iris_X[sel][:, 2:4], iris_y[sel] - 1
    pad = 0.12 * (X.max(0) - X.min(0))
    lo, hi = X.min(0) - pad, X.max(0) + pad
    xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], 300), np.linspace(lo[1], hi[1], 220))
    Gd = np.column_stack([xx.ravel(), yy.ravel()])
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), sharey=True)
    note("## Iris versicolor x virginica (petal length and width)")
    rows = []
    for ax, (mname, fn) in zip(axes, (("FCM", fcm), ("GK", gk), ("MFCM", mfcm))):
        r = best_of(fn, X, 2, n_starts=30)
        r = reorder(r, align(r["U"], y))
        a = ari(y, r["labels"])
        fr = fuzzy_rand(r["U"], y)
        U = r["U"][:, 0]
        acc = (r["labels"] == y).mean()
        unsure = ((U > 0.4) & (U < 0.6)).sum()
        rows.append([mname, fmt(a, 2), fmt(fr, 2), f"{100 * acc:.0f}%", unsure])
        if mname == "MFCM":
            rel = share_matrix(r["Uv"])
            note(f"MFCM relevance on Iris (rows: group 1 = versicolor-like, group 2 = virginica-like; "
                 f"cols: petal length, petal width): {rel.round(3).tolist()}")
        Ug = membership_on_grid(mname, r, Gd)[:, 0].reshape(xx.shape)
        cf = ax.contourf(xx, yy, Ug, levels=np.linspace(0, 1, 11), cmap=MEMB_CMAP, alpha=0.6)
        ax.contour(xx, yy, Ug, levels=[0.5], colors=[C["ink"]], linewidths=1.1)
        for c, mk, nm in ((0, "o", "versicolor"), (1, "^", "virginica")):
            s_ = y == c
            ax.scatter(X[s_, 0], X[s_, 1], c=[GROUP[l] for l in r["labels"][s_]], marker=mk, s=30,
                       edgecolors="white", linewidths=0.6, zorder=3, label=nm)
        prototypes(ax, r["Y"], s=130)
        ax.set_title(f"{mname}  (ARI = {a:.2f}, FR = {fr:.2f})")
        ax.set_xlabel("Petal length (cm)")
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("Petal width (cm)")
    h = axes[0].legend(loc="lower right")
    for hd in h.legend_handles:
        hd.set_color(C["ink2"])
    cb = fig.colorbar(cf, ax=axes.ravel().tolist(), shrink=0.85, pad=0.015)
    cb.set_label("Membership in group 1")
    cb.outline.set_visible(False)
    note(md_table(["Method", "ARI", "FR", "accuracy", "flowers with 0.4 < u1 < 0.6"], rows))
    note(f"FR of the uniform answer = {fr_uniform(y, 2):.3f}")
    note()
    save(fig, "fig29_iris_two_groups")


def fig_wdbc(Xw_raw, yw):
    Xw = (Xw_raw - Xw_raw.mean(0)) / Xw_raw.std(0, ddof=1)
    note("## WDBC (569 x 30, z-score, best of 20 starts, m = 2)")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9), sharey=True)
    rows, store = [], {}
    bins = np.linspace(0, 1, 21)
    for ax, (mname, fn) in zip(axes, (("FCM", fcm), ("GK", gk), ("MFCM", mfcm))):
        r = best_of(fn, Xw, 2, n_starts=20)
        r = reorder(r, align(r["U"], yw))            # group 2 <-> malignant
        um = r["U"][:, 1]
        store[mname] = r
        a = ari(yw, r["labels"])
        fr = fuzzy_rand(r["U"], yw)
        acc = (r["labels"] == yw).mean()
        unsure = ((um > 0.4) & (um < 0.6)).sum()
        rows.append([mname, fmt(a, 2), fmt(fr, 2), f"{100 * acc:.1f}%", unsure, r["iterations"]])
        ax.hist([um[yw == 0], um[yw == 1]], bins=bins, stacked=True, color=[C["g1"], C["g2"]],
                edgecolor="white", linewidth=1.0, label=["benign (real)", "malignant (real)"])
        ax.axvline(0.5, color=C["ink"], lw=1)
        ax.set_title(f"{mname}  (ARI = {a:.2f}, FR = {fr:.2f}, accuracy = {100 * acc:.0f}%)")
        ax.set_xlabel("Membership in the 'malignant type' group")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Number of patients")
    axes[0].legend(loc="upper right")
    save(fig, "fig30_wdbc_memberships")
    note(md_table(["Method", "ARI", "FR", "accuracy", "patients with 0.4 < u < 0.6", "iterations"], rows))
    note(f"FR of the uniform answer = {fr_uniform(yw, 2):.3f}")
    note()
    # PCA view of the FCM result
    r = store["FCM"]
    um = r["U"][:, 1]
    Zc = Xw - Xw.mean(0)
    _, S, Vt = np.linalg.svd(Zc, full_matrices=False)
    P = Zc @ Vt[:2].T
    expl = (S[:2] ** 2 / (S ** 2).sum())
    note(f"PCA explained variance PC1, PC2: {expl.round(3).tolist()}")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharex=True, sharey=True)
    ax = axes[0]
    for c, nm, mk in ((0, "benign", "o"), (1, "malignant", "^")):
        s_ = yw == c
        ax.scatter(P[s_, 0], P[s_, 1], s=18, c=GROUP[c], marker=mk, edgecolors="white", linewidths=0.5,
                   label=nm, zorder=3)
    ax.set_title("Real diagnosis (not used by the algorithm)")
    ax.legend(loc="upper right")
    ax = axes[1]
    sc = ax.scatter(P[:, 0], P[:, 1], s=18, c=1 - um, cmap=MEMB_CMAP, vmin=0, vmax=1, edgecolors="white",
                    linewidths=0.4, zorder=3)
    unsure = (um > 0.4) & (um < 0.6)
    ax.scatter(P[unsure, 0], P[unsure, 1], s=70, facecolors="none", edgecolors=C["ink"], lw=1.0, zorder=4,
               label=f"uncertain: 0.4 < u < 0.6 ({unsure.sum()} patients)")
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("FCM membership in the 'benign type' group")
    cb.outline.set_visible(False)
    ax.set_title("FCM memberships (blue = benign type)")
    ax.legend(loc="upper right")
    for a in axes:
        a.set_aspect("equal", adjustable="box")
        a.set_xlabel(f"Principal component 1 ({100 * expl[0]:.0f}% of the variance)")
    axes[0].set_ylabel(f"Principal component 2 ({100 * expl[1]:.0f}% of the variance)")
    save(fig, "fig31_wdbc_pca_fcm")


# ===========================================================================
# Part 7b - where MFCM wins, and how to read its per-variable memberships
# ===========================================================================
def fr_hand_example():
    U = np.array([[0.9, 0.1], [0.7, 0.3], [0.2, 0.8]])
    ref = np.array([0, 0, 1])
    note("## Fuzzy Rand index by hand (a, b in class 1; c in class 2)")
    note(f"FR(fuzzy) = {fuzzy_rand(U, ref):.4f}; FR(crisp correct) = "
         f"{fuzzy_rand(np.array([[1, 0], [1, 0], [0, 1.0]]), ref):.4f}; FR(uniform) = {fr_uniform(ref, 2):.4f}")
    note()


def two_rows_data(seed=1):
    """Two long, thin, parallel groups that differ only in variable 2 (sizes 200 and 100)."""
    rng = np.random.default_rng(seed)
    g1 = np.column_stack([rng.uniform(-6, 6, 200), rng.normal(0, 0.05, 200)])
    g2 = np.column_stack([rng.uniform(-6, 6, 100), rng.normal(-0.17, 0.05, 100)])
    return np.vstack([g1, g2]), np.r_[np.zeros(200, int), np.ones(100, int)]


def three_rows_data(seed=42):
    """Three long, thin, parallel groups of 200, 100 and 50 objects, separated only in y."""
    rng = np.random.RandomState(seed)
    n1, n2, n3 = 200, 100, 50
    x1 = rng.normal(0, 2.8, n1); y1 = rng.normal(0, 0.05, n1)
    x2 = rng.normal(0.3, 2.5, n2); y2 = rng.normal(-0.13, 0.04, n2)
    x3 = rng.normal(-0.3, 2.2, n3); y3 = rng.normal(0.11, 0.04, n3)
    X = np.vstack([np.column_stack([x1, y1]), np.column_stack([x2, y2]), np.column_stack([x3, y3])])
    return X, np.r_[np.zeros(n1, int), np.ones(n2, int), np.full(n3, 2)]


VAR_SHADE = {(0, 0): "#9ec5f4", (0, 1): C["g1"], (1, 0): blend(C["g2"], "#ffffff", 0.55), (1, 1): C["g2"]}


def fig_mfcm_wins_rows():
    X, y = two_rows_data()
    res = {}
    for mname, fn in (("FCM", fcm), ("GK", gk), ("MFCM", mfcm)):
        r = best_of(fn, X, 2, n_starts=40)
        res[mname] = reorder(r, align(r["U"], y))
    lo, hi = np.array([-6.6, -0.42]), np.array([6.6, 0.24])
    xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], 330), np.linspace(lo[1], hi[1], 230))
    Gd = np.column_stack([xx.ravel(), yy.ravel()])
    # four reference objects: both ends of both rows
    targets = [(-5, 0, 0), (5, 0, 0), (-5, -0.17, 1), (5, -0.17, 1)]
    picks = []
    for tx, ty, cls in targets:
        idx = np.where(y == cls)[0]
        picks.append(idx[np.argmin((X[idx, 0] - tx) ** 2 + ((X[idx, 1] - ty) * 20) ** 2)])
    pnames = ["P1", "P2", "P3", "P4"]

    note("## MFCM wins: two thin parallel strips that differ only in variable 2 (200 + 100 objects)")
    rows = []
    fig = plt.figure(figsize=(13.5, 5.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.55, 3], hspace=0.55)
    top = fig.add_subplot(gs[0, :])
    top.scatter(X[:, 0], X[:, 1], s=4, c=[GROUP[c] for c in y], linewidths=0)
    top.set_aspect("equal", adjustable="datalim")
    top.set_xlim(lo[0], hi[0])
    top.set_yticks([]); top.grid(False)
    top.set_title("The same data to scale: variable 1 spreads over 12 units; the distance between the groups is 0.17")
    axes = [fig.add_subplot(gs[1, c]) for c in range(3)]
    for ax, (mname, r) in zip(axes, res.items()):
        a, fr = ari(y, r["labels"]), fuzzy_rand(r["U"], y)
        rows.append([mname, fmt(a, 2), fmt(fr, 2)])
        U = membership_on_grid(mname, r, Gd)[:, 0].reshape(xx.shape)
        cf = ax.contourf(xx, yy, U, levels=np.linspace(0, 1, 11), cmap=MEMB_CMAP, alpha=0.6)
        ax.contour(xx, yy, U, levels=[0.5], colors=[C["ink"]], linewidths=1.1)
        scatter_groups(ax, X, r["labels"], s=11)
        prototypes(ax, r["Y"], s=120)
        for nm, j in zip(pnames, picks):
            ax.annotate(nm, X[j], xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.5,
                        weight="semibold", color=C["ink"], zorder=8)
        ax.set_title(f"{mname}  (ARI = {a:.2f}, FR = {fr:.2f})")
        ax.set_xlabel("Variable 1")
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
        note(f"{mname}: prototypes = {r['Y'].round(3).tolist()}")
    axes[0].set_ylabel("Variable 2 (stretched axis)")
    cb = fig.colorbar(cf, ax=axes, shrink=0.9, pad=0.012)
    cb.set_label("Membership in group 1")
    cb.outline.set_visible(False)
    save(fig, "fig26_mfcm_wins_two_rows")
    note(md_table(["Method", "ARI", "FR"], rows))
    note(f"FR of the uniform answer = {fr_uniform(y, 2):.3f}")

    m = res["MFCM"]
    rel = share_matrix(m["Uv"])
    note(f"participation matrix A of MFCM (rows = groups, columns = variable 1, variable 2): {rel.round(3).tolist()}")
    note(f"vote matrix V of MFCM: {vote_matrix(m['Uv']).round(3).tolist()}")
    w_, pi_ = votes(m["Uv"])
    for nm, j in zip(["P1", "P2", "P3", "P4"], picks):
        note(f"{nm}: weights w_jv = {w_[j].round(3).tolist()}, votes pi_ijv (rows groups) = {pi_[j].round(3).tolist()}")
    tab = []
    for nm, j in zip(pnames, picks):
        uv = m["Uv"][j]
        tab.append([nm, f"({X[j, 0]:.2f}, {X[j, 1]:.3f})", y[j] + 1, fmt(res["FCM"]["U"][j, 0]),
                    fmt(res["GK"]["U"][j, 0]), fmt(m["U"][j, 0])] + [fmt(v) for v in uv.ravel()])
    note(md_table(["Object", "(x1, x2)", "true group", "FCM u1", "GK u1", "MFCM u1",
                   "u11", "u12", "u21", "u22"], tab))
    note()

    # per-variable membership maps + explanation bars
    Uvg = mfcm_grid(m, Gd)
    fig = plt.figure(figsize=(13.5, 6.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.9], wspace=0.28, hspace=0.62)
    for i in range(2):
        for v in range(2):
            ax = fig.add_subplot(gs[i, v])
            Z = Uvg[:, i, v].reshape(xx.shape)
            im = ax.contourf(xx, yy, Z, levels=np.linspace(0, 1, 11), cmap=SEQ_CMAP)
            ax.scatter(X[:, 0], X[:, 1], s=5, c=C["ink2"], alpha=0.35, linewidths=0, zorder=3)
            prototypes(ax, m["Y"], s=90)
            for nm, j in zip(pnames, picks):
                ax.scatter(*X[j], marker="D", s=34, c=C["ink"], edgecolors="white", zorder=7)
                ax.annotate(nm, X[j], xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8,
                            weight="semibold", color=C["ink"], zorder=8)
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
            ax.set_title(f"u of group {i + 1} through variable {v + 1}")
            if v == 0:
                ax.set_ylabel("Variable 2 (stretched)")
            if i == 1:
                ax.set_xlabel("Variable 1")
    cax = fig.add_axes([0.08, 0.005, 0.5, 0.022])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    cbar.set_label("Per-variable membership $u_{ijv}$")
    cbar.outline.set_visible(False)
    # right column, top: composition of four objects
    ax = fig.add_subplot(gs[0, 2])
    yb = np.arange(4)[::-1]
    left = np.zeros(4)
    for (i, v) in ((0, 0), (0, 1), (1, 0), (1, 1)):
        w = np.array([m["Uv"][j, i, v] for j in picks])
        ax.barh(yb, w, left=left, color=VAR_SHADE[(i, v)], edgecolor="white", linewidth=1.5, height=0.62,
                label=f"group {i + 1}, variable {v + 1}")
        for yy_, ww, ll in zip(yb, w, left):
            if ww > 0.12:
                ax.text(ll + ww / 2, yy_, f"{ww:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if (v == 1) else C["ink"], weight="semibold")
        left += w
    ax.set_yticks(yb); ax.set_yticklabels(pnames)
    ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.grid(axis="y", visible=False)
    ax.set_title("Where the membership of each object comes from")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=7.8)
    # right column, bottom: relevance of each variable for each group
    ax = fig.add_subplot(gs[1, 2])
    for i in range(2):
        ax.barh([1 - i], [rel[i, 0]], color=VAR_SHADE[(i, 0)], edgecolor="white", linewidth=1.5, height=0.55)
        ax.barh([1 - i], [rel[i, 1]], left=[rel[i, 0]], color=VAR_SHADE[(i, 1)], edgecolor="white",
                linewidth=1.5, height=0.55)
        ax.text(rel[i, 0] + rel[i, 1] / 2, 1 - i, f"variable 2: {rel[i, 1]:.2f}", ha="center", va="center",
                fontsize=8.5, color="white", weight="semibold")
    ax.set_yticks([1, 0]); ax.set_yticklabels(["group 1", "group 2"])
    ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.grid(axis="y", visible=False)
    ax.set_title("Participation matrix A: row = group, $a_{iv}$")
    save(fig, "fig27_mfcm_per_variable_two_rows")
    return X, y, res


def fig_mfcm_wins_d3():
    X, y = three_rows_data()
    note("## MFCM wins: three thin parallel strips (one sample, seed 42, best of 40 starts, m = 2)")
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.5), sharey=True)
    ax = axes[0]
    for c in range(3):
        s_ = y == c
        ax.scatter(X[s_, 0], X[s_, 1], s=9, c=GROUP[c], marker=MARK[c], edgecolors="white", linewidths=0.3,
                   label=f"class {c + 1}", zorder=3)
    ax.set_title("Reference classes (not used)")
    ax.legend(loc="upper left", fontsize=8)
    rows = []
    for ax, (mname, fn) in zip(axes[1:], (("FCM", fcm), ("GK", gk), ("MFCM", mfcm))):
        r = best_of(fn, X, 3, n_starts=40)
        r = reorder(r, align(r["U"], y))
        a, fr = ari(y, r["labels"]), fuzzy_rand(r["U"], y)
        rows.append([mname, fmt(a, 2), fmt(fr, 2)])
        scatter_groups(ax, X, r["labels"], s=9, k=3)
        prototypes(ax, r["Y"], s=100)
        ax.set_title(f"{mname}  (ARI = {a:.2f}, FR = {fr:.2f})")
        if mname == "MFCM":
            note(f"participation matrix A of MFCM on the three strips (rows = groups, columns = x, y): {share_matrix(r['Uv']).round(3).tolist()}")
            note(f"vote matrix V of MFCM: {vote_matrix(r['Uv']).round(3).tolist()}")
            note(f"MFCM prototypes: {r['Y'].round(3).tolist()}")
    for ax in axes:
        ax.set_xlabel("x"); ax.set_ylim(-0.32, 0.3)
    axes[0].set_ylabel("y (stretched axis)")
    save(fig, "fig28_mfcm_wins_d3")
    note(md_table(["Method", "ARI", "FR"], rows))
    note(f"FR of the uniform answer = {fr_uniform(y, 3):.3f}")
    note()


def replication_study(n_rep=20, starts=15):
    """Repeat the two 'MFCM wins' experiments on fresh samples."""
    note(f"## Replication study ({n_rep} new samples per dataset, best of {starts} starts, m = 2): mean (sd)")
    rows = []
    for dname, gen, k in (("two thin strips", two_rows_data, 2), ("three thin strips", three_rows_data, 3)):
        sc = {m: [] for m in ("FCM", "GK", "MFCM")}
        for s in range(n_rep):
            X, y = gen(seed=1000 + s)
            for mname, fn in (("FCM", fcm), ("GK", gk), ("MFCM", mfcm)):
                r = best_of(fn, X, k, n_starts=starts, seed=s)
                sc[mname].append((ari(y, r["labels"]), fuzzy_rand(r["U"], y)))
        row = [dname]
        for mname in ("FCM", "GK", "MFCM"):
            a = np.array(sc[mname])
            row.append(f"{a[:, 0].mean():.2f} ({a[:, 0].std(ddof=1):.2f}) / {a[:, 1].mean():.2f} ({a[:, 1].std(ddof=1):.2f})")
        rows.append(row)
        print("replication", dname, "done")
    note(md_table(["Data", "FCM ARI / FR", "GK ARI / FR", "MFCM ARI / FR"], rows))
    note()


# ===========================================================================
# Part 8 - ARI, NMI and FR on six objects
# ===========================================================================
def nmi(a, b):
    """Normalized mutual information, arithmetic mean of the two entropies
    (the same choice as metrics.py, which calls scikit-learn)."""
    _, ai = np.unique(np.asarray(a), return_inverse=True)
    _, bi = np.unique(np.asarray(b), return_inverse=True)
    M = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(M, (ai, bi), 1)
    P = M / M.sum()
    pa, pb = P.sum(1), P.sum(0)
    nz = P > 0
    info = np.sum(P[nz] * np.log(P[nz] / np.outer(pa, pb)[nz]))
    ent = lambda p: -np.sum(p[p > 0] * np.log(p[p > 0]))  # noqa: E731
    ha, hb = ent(pa), ent(pb)
    if ha == 0 and hb == 0:
        return 1.0
    return info / ((ha + hb) / 2.0)


def rand_index(a, b):
    a, b = np.asarray(a), np.asarray(b)
    same_a = a[:, None] == a[None, :]
    same_b = b[:, None] == b[None, :]
    iu = np.triu_indices(len(a), 1)
    return float(np.mean(same_a[iu] == same_b[iu]))


METRIC_CLASSES = np.array([0, 0, 0, 1, 1, 1])                 # objects 1-3 in class P, 4-6 in class Q
METRIC_U1 = np.array([0.9, 0.8, 0.4, 0.3, 0.1, 0.2])          # membership in group 1
METRIC_U = np.column_stack([METRIC_U1, 1 - METRIC_U1])
METRIC_GROUPS = METRIC_U.argmax(1)                             # G1 = {1, 2}, G2 = {3, 4, 5, 6}


def metrics_hand_example():
    cls, grp, U = METRIC_CLASSES, METRIC_GROUPS, METRIC_U
    n = len(cls)
    M = np.zeros((2, 2), int)
    np.add.at(M, (cls, grp), 1)
    comb = lambda x: x * (x - 1) // 2  # noqa: E731
    s_ij, s_a, s_b, tot = comb(M).sum(), comb(M.sum(1)).sum(), comb(M.sum(0)).sum(), comb(n)
    expected = s_a * s_b / tot
    note("## ARI, NMI and FR by hand (6 objects, classes P = 1-3, Q = 4-6; u_1 = 0.9 0.8 0.4 0.3 0.1 0.2)")
    note(f"groups (largest membership) = {(grp + 1).tolist()}; contingency (rows P, Q; columns G1, G2) = {M.tolist()}")
    note(f"pairs = {tot}; together in both = {s_ij}; together in classes = {s_a}; "
         f"together in groups = {s_b}; apart in both = {tot - s_a - s_b + s_ij}")
    note(f"RI = {rand_index(cls, grp):.4f}; expected index = {expected:.4f}; max index = {(s_a + s_b) / 2:.4f}; "
         f"ARI = {ari(cls, grp):.4f}")
    pa, pb = M.sum(1) / n, M.sum(0) / n
    H = lambda p: -np.sum(p[p > 0] * np.log2(p[p > 0]))  # noqa: E731
    P = M / n
    terms = [[P[i, j] * np.log2(P[i, j] / (pa[i] * pb[j])) if P[i, j] > 0 else 0.0 for j in range(2)] for i in range(2)]
    info = float(np.sum(terms))
    note(f"H(classes) = {H(pa):.4f} bits; H(groups) = {H(pb):.4f} bits; "
         f"terms of I = {np.round(terms, 4).tolist()}; I = {info:.4f} bits; NMI = {nmi(cls, grp):.4f}")
    rows = []
    for a, b in itertools.combinations(range(n), 2):
        d = U[a, 0] - U[b, 0]
        e_cl = 1 - d ** 2
        e_ref = 1.0 if cls[a] == cls[b] else 0.0
        rows.append([f"{a + 1},{b + 1}", "yes" if cls[a] == cls[b] else "no", f"{d:+.1f}", f"{e_cl:.2f}",
                     f"{e_ref:.0f}", f"{abs(e_cl - e_ref):.2f}"])
    note(md_table(["Pair", "Same class?", "u1a - u1b", "E clustering", "E classes", "Disagreement"], rows))
    note(f"sum of disagreements = {sum(float(r[-1]) for r in rows):.2f}; FR = {fuzzy_rand(U, cls):.4f}; "
         f"FR(hard memberships of the same groups) = {fuzzy_rand(np.eye(2)[grp], cls):.4f}; "
         f"FR(uniform) = {fr_uniform(cls, 2):.4f}")
    rnd = []
    for g1 in itertools.combinations(range(n), 2):
        g = np.ones(n, int)
        g[list(g1)] = 0
        rnd.append((rand_index(cls, g), ari(cls, g), nmi(cls, g)))
    rnd = np.array(rnd)
    note(f"random groups of sizes 2 and 4 (all {len(rnd)} choices): mean RI = {rnd[:, 0].mean():.4f}, "
         f"mean ARI = {rnd[:, 1].mean():.4f}, mean NMI = {rnd[:, 2].mean():.4f}")
    note()


def fig_metrics_example():
    cls, grp, U = METRIC_CLASSES, METRIC_GROUPS, METRIC_U
    n = len(cls)
    names = [f"{j + 1} ({'P' if c == 0 else 'Q'})" for j, c in enumerate(cls)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), gridspec_kw=dict(width_ratios=[1.05, 1, 1], wspace=0.32))
    stacked_bars(axes[0], U, names, "Memberships of the six objects")
    axes[0].set_xlabel("group 1 (blue) | group 2 (orange)")
    axes[0].set_ylabel("object (class)")
    agree_col = {"both": blend(C["g1"], "#ffffff", 0.55), "apart": C["neutral"], "no": C["g2"]}
    vals = np.zeros((n, n))
    for ax, kind in ((axes[1], "pairs"), (axes[2], "fr")):
        ax.set_xlim(0.5, n + 0.5); ax.set_ylim(n + 0.5, 0.5); ax.set_aspect("equal")
        ax.set_xticks(range(1, n + 1)); ax.set_yticks(range(1, n + 1))
        ax.grid(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
        ax.xaxis.tick_top()
        total = 0.0
        for a, b in itertools.combinations(range(n), 2):
            x, y = b + 1, a + 1
            same_c, same_g = cls[a] == cls[b], grp[a] == grp[b]
            if kind == "pairs":
                key = ("both" if same_c else "apart") if same_c == same_g else "no"
                ax.add_patch(plt.Rectangle((x - 0.46, y - 0.46), 0.92, 0.92, color=agree_col[key], lw=0))
                ax.text(x, y, ("T" if same_c else "A") + "/" + ("T" if same_g else "A"), ha="center", va="center",
                        fontsize=8.5, color="white" if key == "no" else C["ink"])
            else:
                e_cl = 1 - (U[a, 0] - U[b, 0]) ** 2
                dis = abs(e_cl - (1.0 if same_c else 0.0))
                total += dis
                ax.add_patch(plt.Rectangle((x - 0.46, y - 0.46), 0.92, 0.92, color=SEQ_CMAP(dis), lw=0))
                ax.text(x, y, f"{dis:.2f}", ha="center", va="center", fontsize=8.5,
                        color="white" if dis > 0.55 else C["ink"])
        if kind == "pairs":
            ax.set_title("Pairs: class / group\n(T together, A apart)")
            for i, (key, lab) in enumerate((("both", "agree: together in both"), ("apart", "agree: apart in both"),
                                            ("no", "disagree"))):
                ax.add_patch(plt.Rectangle((0.7, 4.3 + 0.62 * i), 0.4, 0.4, color=agree_col[key], lw=0))
                ax.text(1.3, 4.5 + 0.62 * i, lab, va="center", fontsize=8.5, color=C["ink2"])
            ax.text(0.7, 6.4, "RI = (4 + 6) / 15 = 0.667", fontsize=9, color=C["ink"])
        else:
            ax.set_title("FR: disagreement of each pair\n" + r"$|E^{\rm clustering}-E^{\rm classes}|$")
            ax.text(0.7, 5.2, f"sum = {total:.2f}", fontsize=9, color=C["ink"])
            ax.text(0.7, 5.8, f"FR = 1 - {total:.2f} / 15 = {1 - total / 15:.2f}", fontsize=9, color=C["ink"])
    save(fig, "fig32_metrics_example")


# ===========================================================================
# Part 9 - repetitions and Monte Carlo
# ===========================================================================
MC_CENTERS = np.array([[0.0, 0.0], [2.6, 0.3], [6.5, 0.5], [1.0, 4.5], [5.5, 4.8]])
MC_SIZES = [50, 50, 20, 30, 10]
MC_SD = 0.7
MC_COLORS = [C["g1"], C["g2"], C["g3"], C["fcm"], C["mfcm"]]
MC_MARKS = ["o", "s", "^", "D", "v"]


def mc_sample(rng):
    """One Monte Carlo replication: a new sample of five Gaussian groups of different sizes."""
    X = np.vstack([rng.normal(c, MC_SD, size=(n, 2)) for c, n in zip(MC_CENTERS, MC_SIZES)])
    return X, np.repeat(np.arange(len(MC_SIZES)), MC_SIZES)


def mc_study(mc=50, rep=10, seed=2024, m=2.0):
    """mc replications x rep random starts, FCM, the run with the lowest J is kept."""
    rng = np.random.default_rng(seed)
    k = len(MC_SIZES)
    out = []
    for _ in range(mc):
        X, y = mc_sample(rng)
        runs = []
        for _ in range(rep):
            idx = rng.choice(len(X), size=k, replace=False)
            runs.append(fcm(X, X[idx], m=m))
        Js = np.array([r["J"] for r in runs])
        best = int(np.argmin(Js))
        score = lambda r: (ari(y, r["labels"]), nmi(y, r["labels"]), fuzzy_rand(r["U"], y))  # noqa: E731
        scores = [score(r) for r in runs]
        worst = int(np.argmax(Js))
        out.append(dict(X=X, y=y, Js=Js, best=best, res=runs[best], kept=scores[best],
                        worst=worst, worst_res=runs[worst], worst_scores=scores[worst],
                        first=scores[0], by_ari=max(scores, key=lambda s: s[0])))
    return out


def fig_mc_flow(study):
    fig, ax = plt.subplots(figsize=(12, 6.3))
    blank(ax)
    ax.set_xlim(0, 12); ax.set_ylim(0, 6.6)
    frame = dict(boxstyle="round,pad=0.02,rounding_size=0.12", fc="none", lw=1.0, ls=(0, (4, 3)))
    ax.add_patch(FancyBboxPatch((0.25, 1.45), 11.5, 5.0, ec=C["muted"], **frame))
    ax.text(0.45, 6.2, "Monte Carlo: replication r = 1, 2, ..., mc", color=C["ink2"], fontsize=9.5, va="center")
    ax.add_patch(FancyBboxPatch((3.45, 3.55), 8.05, 2.35, ec=C["muted"], **frame))
    ax.text(3.65, 5.65, "repetitions: run s = 1, 2, ..., rep", color=C["ink2"], fontsize=9.5, va="center")
    W, H = 2.3, 1.05
    box(ax, (1.8, 4.55), "1  New sample $X^{(r)}$\nfrom the generator", W, H, fs=9.5)
    box(ax, (4.95, 4.55), "2  Random start\n$k$ objects become\nthe prototypes", W, H, fs=9.5)
    box(ax, (7.55, 4.55), "3  Run the algorithm\nuntil it stops", W, H, fs=9.5)
    box(ax, (10.15, 4.55), "4  Criterion $J_s$ and\nmemberships $U_s$", W, H, fs=9.5)
    arrow(ax, (2.95, 4.55), (3.8, 4.55))
    arrow(ax, (6.1, 4.55), (6.4, 4.55))
    arrow(ax, (8.7, 4.55), (9.0, 4.55))
    arrow(ax, (10.15, 5.08), (4.95, 5.08), rad=0.06)
    ax.text(7.55, 5.6, "next start, until s = rep", color=C["ink2"], fontsize=8.5, ha="center", va="center")
    box(ax, (10.15, 2.35), "5  Keep the run with\nthe smallest criterion\n(E1)", W, 1.15, ec=C["g1"], lw=1.6,
        weight="semibold", fs=9.5)
    arrow(ax, (10.15, 3.55), (10.15, 2.93))
    box(ax, (6.95, 2.35), "6  Compare it with\nthe classes: ARI, NMI\nand FR of replication r (E2)", 2.6, 1.15,
        ec=C["g1"], lw=1.6, weight="semibold", fs=9.5)
    arrow(ax, (9.0, 2.35), (8.25, 2.35))
    box(ax, (3.55, 2.35), "7  Write row r of\nthe results table", W, 1.15, fs=9.5)
    arrow(ax, (5.65, 2.35), (4.7, 2.35))
    arrow(ax, (2.4, 2.35), (1.8, 2.35), style="-")
    arrow(ax, (1.8, 2.35), (1.8, 4.07))
    ax.text(1.68, 3.2, "next\nreplication", color=C["ink2"], fontsize=8.5, ha="right", va="center")
    box(ax, (3.55, 0.6), "8  After r = mc: mean and\nstandard deviation of each score (E3)", 4.6, 0.85,
        ec=C["g1"], lw=1.6, weight="semibold", fs=9.5)
    arrow(ax, (3.55, 1.77), (3.55, 1.03))
    # the results table, with the values of the example of section 9.5
    rows = [("1", study[0]["kept"]), ("2", study[1]["kept"]), ("3", study[2]["kept"]), ("...", None),
            (str(len(study)), study[-1]["kept"])]
    tx, ty, cw, rh = 7.9, 0.04, 0.75, 0.19
    ax.text(tx - 0.3, ty + 6.3 * rh, "results table", ha="left", va="center", fontsize=8.5, color=C["ink2"])
    for j, h in enumerate(["r", "ARI", "NMI", "FR"]):
        ax.text(tx + j * cw, ty + 5.1 * rh, h, ha="center", va="center", fontsize=8.5, color=C["ink"],
                weight="semibold")
        for i, (r, vals) in enumerate(rows):
            txt = r if j == 0 else ("..." if vals is None else f"{vals[j - 1]:.3f}")
            ax.text(tx + j * cw, ty + (4 - i) * rh, txt, ha="center", va="center", fontsize=8.5, color=C["ink2"])
    ax.plot([tx - 0.3, tx + 3 * cw + 0.3], [ty + 4.6 * rh] * 2, color=C["axis"], lw=0.8)
    ax.text(11.75, 6.72, "blue outline = steps that use the criterion or the classes", ha="right", fontsize=8,
            color=C["ink2"])
    save(fig, "fig33_mc_flow")


def fig_mc_example(study, show=(0, 1, 2)):
    k = len(MC_SIZES)
    fig = plt.figure(figsize=(16, 9.4))
    gs = fig.add_gridspec(len(show), 5, width_ratios=[1, 0.85, 1, 1, 1.25], wspace=0.3, hspace=0.42)
    lim = dict(xlim=(-2.3, 8.8), ylim=(-2.3, 7.0))
    for row, r in enumerate(show):
        rec = study[r]
        X, y = rec["X"], rec["y"]
        ax = fig.add_subplot(gs[row, 0])
        for c in range(k):
            sel = y == c
            ax.scatter(X[sel, 0], X[sel, 1], s=13, c=MC_COLORS[c], marker=MC_MARKS[c], edgecolors="white",
                       linewidths=0.4)
        ax.set(**lim); ax.set_aspect("equal")
        ax.set_title(f"Replication {r + 1}: a new sample", fontsize=9.5)
        ax.set_ylabel(f"r = {r + 1}", fontsize=10, color=C["g1"], weight="semibold", rotation=0, labelpad=22)
        # J of the repetitions
        ax = fig.add_subplot(gs[row, 1])
        Js = rec["Js"]
        s = np.arange(1, len(Js) + 1)
        ax.scatter(s, Js, s=34, c=C["muted"], zorder=3)
        ax.scatter(s[rec["best"]], Js[rec["best"]], s=90, facecolors="none", edgecolors=C["g2"], linewidths=1.8,
                   zorder=4)
        ax.annotate("kept", (s[rec["best"]], Js[rec["best"]]), xytext=(0, -16), textcoords="offset points",
                    ha="center", fontsize=8, color=C["g2"])
        span = Js.max() - Js.min()
        pad = max(span * 0.25, Js.min() * 0.04)
        ax.set_ylim(Js.min() - pad, Js.max() + pad)
        ax.set_xticks(s)
        ax.set_xlabel("start s", fontsize=8.5)
        ax.set_title(f"$J$ of the {len(Js)} starts", fontsize=9.5)
        # the run with the largest J and the kept run
        for col, res, sc, name in ((2, rec["worst_res"], rec["worst_scores"], f"Run {rec['worst'] + 1}, J = {Js.max():.1f}"),
                                   (3, rec["res"], rec["kept"], f"Kept run {rec['best'] + 1}, J = {Js.min():.1f}")):
            ax = fig.add_subplot(gs[row, col])
            perm = align(res["U"], y)
            lab = np.argsort(perm)[res["labels"]]  # group index -> matching class index
            for c in range(k):
                sel = lab == c
                ax.scatter(X[sel, 0], X[sel, 1], s=13, c=MC_COLORS[c], marker=MC_MARKS[c], edgecolors="white",
                           linewidths=0.4)
            wrong = lab != y
            ax.scatter(X[wrong, 0], X[wrong, 1], s=46, facecolors="none", edgecolors=C["ink"], linewidths=0.9)
            ax.scatter(res["Y"][:, 0], res["Y"][:, 1], marker="X", s=90, c=C["ink"], edgecolors="white",
                       linewidths=1.0, zorder=6)
            ax.set(**lim); ax.set_aspect("equal")
            a_, n_, f_ = sc
            ax.set_title(f"{name}\nARI {a_:.2f}, NMI {n_:.2f}, FR {f_:.2f}", fontsize=9.5)
    # all replications
    ax = fig.add_subplot(gs[:, 4])
    kept = np.array([r_["kept"] for r_ in study])
    first = np.array([r_["first"] for r_ in study])
    rng = np.random.default_rng(0)
    for j, name in enumerate(["ARI", "NMI", "FR"]):
        for off, vals, col, lab in ((-0.2, first[:, j], C["muted"], "one start (rep = 1)"),
                                    (0.2, kept[:, j], C["g1"], f"best of {len(study[0]['Js'])} starts")):
            x = j + off + rng.uniform(-0.07, 0.07, len(vals))
            ax.scatter(x, vals, s=12, c=col, alpha=0.75, label=lab if j == 0 else None, zorder=3)
            mu, sd = vals.mean(), vals.std()
            ax.errorbar(j + off + 0.12, mu, yerr=sd, fmt="_", color=C["ink"], ms=10, lw=1.2, capsize=3, zorder=4)
            ax.text(j + off, 0.628, f"{mu:.2f}\n({sd:.2f})", ha="center", va="bottom", fontsize=7.5,
                    color=C["ink2"])
    ax.set_xticks(range(3)); ax.set_xticklabels(["ARI", "NMI", "FR"])
    ax.set_xlim(-0.55, 2.55); ax.set_ylim(0.62, 1.02)
    ax.set_title(f"All {len(study)} replications: the values\nand their mean $\\pm$ standard deviation", fontsize=9.5)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.12), fontsize=8, scatterpoints=1)
    ax.grid(axis="x", visible=False)
    save(fig, "fig34_mc_example")


def mc_numbers(study):
    rep = len(study[0]["Js"])
    note(f"## Monte Carlo example (FCM, m = 2, k = 5, sizes {MC_SIZES}, sd {MC_SD}; mc = {len(study)}, rep = {rep})")
    above = np.mean([np.mean(r["Js"] > r["Js"].min() * 1.001) for r in study])
    note(f"share of starts that ended above the smallest J of their replication = {above:.3f}")
    for i in range(3):
        r = study[i]
        note(f"replication {i + 1}: J = {np.round(r['Js'], 1).tolist()}, kept s = {r['best'] + 1}, "
             f"ARI/NMI/FR kept = {np.round(r['kept'], 3).tolist()}, first start = {np.round(r['first'], 3).tolist()}")
    rows = []
    for name, key in (("one start (rep = 1)", "first"), (f"best of {rep} by J", "kept"),
                      (f"best of {rep} by ARI (uses the classes)", "by_ari")):
        a = np.array([r[key] for r in study])
        rows.append([name] + [f"{a[:, j].mean():.3f} ({a[:, j].std():.3f})" for j in range(3)])
    note(md_table(["Choice", "ARI", "NMI", "FR"], rows))
    note(f"FR of the uniform answer = {fr_uniform(study[0]['y'], len(MC_SIZES)):.3f}")
    note()


IRIS_VARS = ["sepal length", "sepal width", "petal length", "petal width"]
IRIS_SPECIES = ["setosa", "versicolor", "virginica"]


def explain_bars(ax, w, pi, vnames, title_right):
    """One object: block width = weight w_jv of variable v, block colors = votes pi_ijv of that variable."""
    order = np.argsort(-w)
    x0 = 0.0
    for v in order:
        yb = 0.0
        for i in range(pi.shape[0]):
            ax.add_patch(plt.Rectangle((x0, yb), w[v], pi[i, v], fc=GROUP[i], ec="white", lw=1.0))
            yb += pi[i, v]
        if w[v] > 0.07:
            ax.text(x0 + w[v] / 2, 1.05, vnames[v], ha="center", va="bottom", fontsize=8.3, color=C["ink2"])
        x0 += w[v]
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.3)
    ax.set_yticks([]); ax.grid(False)
    for s in ("left", "top", "right"):
        ax.spines[s].set_visible(False)
    ax.text(1.01, 0.5, title_right, transform=ax.transAxes, fontsize=8.6, va="center", color=C["ink"])


def fig_iris_mfcm(iris_X, iris_y):
    """MFCM on the four Iris measurements: what A and V say, flower by flower."""
    X, y = iris_X, iris_y
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    m = best_of(mfcm, Z, 3, n_starts=50)
    m = reorder(m, align(m["U"], y))
    f = best_of(fcm, Z, 3, n_starts=50)
    A, V = share_matrix(m["Uv"]), vote_matrix(m["Uv"])
    cm = np.zeros((3, 3), int)
    np.add.at(cm, (y, m["labels"]), 1)
    proto_cm = m["Y"] * X.std(0, ddof=1) + X.mean(0)
    note("## MFCM on Iris, 4 variables (z-score, k = 3, best of 50 starts, m = 2)")
    note(f"MFCM ARI = {ari(y, m['labels']):.3f}, FR = {fuzzy_rand(m['U'], y):.3f}; FCM ARI = {ari(y, f['labels']):.3f}, "
         f"FR = {fuzzy_rand(f['U'], y):.3f}; uniform FR = {fr_uniform(y, 3):.3f}")
    note(f"confusion (rows setosa, versicolor, virginica; columns MFCM groups 1-3): {cm.tolist()}")
    note(f"prototypes in cm: {proto_cm.round(2).tolist()}")
    note(md_table(["A (participation)"] + IRIS_VARS, [[f"group {i + 1}"] + [fmt(v, 2) for v in A[i]] for i in range(3)]))
    note(md_table(["V (vote)"] + IRIS_VARS, [[f"group {i + 1}"] + [fmt(v, 2) for v in V[i]] for i in range(3)]))
    sp_means = np.array([X[y == c].mean(0) for c in range(3)])
    note(f"species means (cm): {sp_means.round(2).tolist()}")

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.2), gridspec_kw=dict(width_ratios=[1, 1, 0.8]))
    for ax, M, ttl, vmax in ((axes[0], A, "Participation matrix A: where the membership of each group flows", 0.6),
                             (axes[1], V, "Vote matrix V: what each variable says about its group", 1.0)):
        ax.imshow(M, cmap=SEQ_CMAP, vmin=0, vmax=vmax, aspect="auto")
        for (r_, c_), v in np.ndenumerate(M):
            ax.text(c_, r_, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if v > 0.62 * vmax else C["ink"])
        ax.set_xticks(range(4)); ax.set_xticklabels(IRIS_VARS, fontsize=8.5)
        ax.set_yticks(range(3)); ax.set_yticklabels([f"group {i + 1}" for i in range(3)])
        ax.tick_params(length=0); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(ttl, fontsize=10)
    ax = axes[2]
    ax.imshow(cm, cmap=SEQ_CMAP, vmin=0, vmax=50, aspect="auto")
    for (r_, c_), v in np.ndenumerate(cm):
        ax.text(c_, r_, str(v), ha="center", va="center", fontsize=9.5, color="white" if v > 30 else C["ink"])
    ax.set_xticks(range(3)); ax.set_xticklabels([f"group {i + 1}" for i in range(3)], fontsize=8.5)
    ax.set_yticks(range(3)); ax.set_yticklabels(IRIS_SPECIES)
    ax.tick_params(length=0); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Species (rows) in each MFCM group", fontsize=10)
    fig.tight_layout()
    save(fig, "fig_iris_mfcm_matrices")

    w_, pi_ = votes(m["Uv"])
    chosen = [0, 50, 77, 100]                     # flowers 1, 51, 78 and 101 of the file
    fig, axes = plt.subplots(len(chosen), 1, figsize=(11.5, 1.05 * len(chosen) + 0.7))
    for ax, j in zip(axes, chosen):
        u = m["U"][j]
        explain_bars(ax, w_[j], pi_[j], IRIS_VARS,
                     f"group 1  {u[0]:.2f}\ngroup 2  {u[1]:.2f}\ngroup 3  {u[2]:.2f}")
        ax.set_ylabel(f"flower {j + 1}\n({IRIS_SPECIES[y[j]]})", rotation=0, ha="right", va="center", fontsize=9.5)
        if ax is not axes[-1]:
            ax.set_xticks([])
        note(f"flower {j + 1} {X[j].tolist()} ({IRIS_SPECIES[y[j]]}): u = {u.round(3).tolist()}, "
             f"w = {w_[j].round(2).tolist()}, votes (rows groups) = {pi_[j].round(2).tolist()}")
    axes[-1].set_xlabel("Block width: how much of the membership of the flower flows through the variable ($w_{jv}$).  "
                        "Colors: the vote of the variable; blue group 1, orange group 2, green group 3 ($\\pi_{ijv}$).")
    save(fig, "fig_iris_mfcm_flowers")
    note()


# ===========================================================================
def find_datasets(arg):
    if arg:
        return Path(arg)
    for parent in [HERE, *HERE.parents]:
        cand = parent / "datasets"
        if (cand / "iris.txt").exists() and (cand / "wdbc.data").exists():
            return cand
    raise SystemExit("Could not find datasets/iris.txt and datasets/wdbc.data; use --datasets PATH")


def main():
    global FIG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", help="folder containing iris.txt and wdbc.data")
    ap.add_argument("--out", default=str(HERE.parent), help="guide folder (figures/ and numbers.md go here)")
    ap.add_argument("--skip-replication", action="store_true", help="skip the slow replication study")
    args = ap.parse_args()
    dsdir = find_datasets(args.datasets)
    out = Path(args.out)
    FIG = out / "figures"
    FIG.mkdir(parents=True, exist_ok=True)
    setup_style()

    iris_X, iris_y = load_iris(dsdir)
    wdbc_X, wdbc_y = load_wdbc(dsdir)

    fig_learning_types()
    fig_supervised_vs_unsupervised()
    fig_many_groupings()
    fig_process()
    fig_feature_selection(iris_X, iris_y)
    fig_normalization()
    fig_criterion()
    fig_algorithm_families()
    km = fig_kmeans_toy()
    Xb = fig_kmeans_blobs()
    fig_kmeans_local_minima(Xb)
    fig_elbow(Xb)
    fig_hard_boundary(km)
    fig_why_m()
    fig_m_effect()
    fres = fig_fcm_toy()
    fig_kmeans_vs_fcm(km, fres)
    fig_fcm_iris(iris_X, iris_y)
    fig_gk_by_hand()
    fig_gk_vs_fcm_rows()
    mres = fig_mfcm_toy()
    fig_compare_toy(km, fres, mres)
    fr_hand_example()
    metrics_hand_example()
    fig_metrics_example()
    datasets, results = fig_compare_maps()
    fig_compare_profiles(datasets, results)
    fig_mfcm_wins_rows()
    fig_mfcm_wins_d3()
    if not args.skip_replication:
        replication_study()
    fig_iris_mfcm(iris_X, iris_y)
    fig_iris_two_groups(iris_X, iris_y)
    fig_wdbc(wdbc_X, wdbc_y)
    study = mc_study()
    fig_mc_flow(study)
    fig_mc_example(study)
    mc_numbers(study)

    (out / "numbers.md").write_text("# Numbers quoted in the guide (generated by make_figures.py)\n\n"
                                    + "\n".join(NUM) + "\n", encoding="utf-8")
    print("wrote", out / "numbers.md")


if __name__ == "__main__":
    main()
