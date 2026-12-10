"""Statistical comparison of clustering methods over several datasets (or replications).

Used by analysis_real.py, analysis_synthetic.py and build_rmfcm_tex.py, so that the
real and the synthetic experiments are compared in the same way.

    holm(p)                          Holm adjustment of a list of p-values
    signed_rank(a, b)                two-sided Wilcoxon signed-rank p-value of a - b
    sign_test(diff)                  wins, ties, losses and the sign test (Demsar, 2006)
    bayes_signed_rank(diff, rope)    Bayesian signed-rank test (Benavoli et al., 2014, 2017)
    mean_ranks(table)                mean rank of each method (1 = best) over the blocks
    nemenyi_cd(k, N)                 critical difference of the Nemenyi test (alpha = 0.05)
    cd_cliques(ranks, cd)            groups of methods whose ranks differ by less than CD
    plot_cd(ranks, cd, path, title)  critical-difference diagram saved as an image
    plot_cd_grid(panels, path)       several critical-difference diagrams in one image
    cd_figure(tables, path, names)   Friedman (Holm over metrics) + one CD panel per metric, one image
    cd_tikz(ranks, cd, names)        the same diagram as TikZ code (for LaTeX)
    pairwise_comparisons(table, proposed, others, rope)
                                     Wilcoxon (Holm), wins/ties/losses and Bayesian test of each
                                     proposed method against each other method, as a DataFrame

`table` is always a DataFrame with one row per block (dataset, or replication of a
synthetic scenario) and one column per method, higher values being better.
"""
import numpy as np
import pandas as pd
from scipy import stats

# Critical values q_0.05 of the Nemenyi test (Demsar, 2006, Table 5), by number of methods.
NEMENYI_Q = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}
ROPE = 0.01


def holm(p):
    p = np.asarray(p, dtype=float)
    adj, running = np.empty_like(p), 0.0
    for rank, idx in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[idx]))
        adj[idx] = running
    return adj


def signed_rank(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    if len(d) == 0 or np.allclose(d, 0):
        return 1.0
    return float(stats.wilcoxon(d).pvalue)


def sign_test(diff, decimals=3):
    """Wins, ties and losses (equal when rounded to `decimals` = tie) and the two-sided sign
    test of Demsar (2006), with the ties split evenly between wins and losses (an odd one is
    dropped). Returns (wins, ties, losses, p)."""
    d = np.round(np.asarray(diff, float), decimals)
    d = d[np.isfinite(d)]
    w, t, l = int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())
    n = w + l + 2 * (t // 2)
    p = stats.binomtest(w + t // 2, n, 0.5).pvalue if n else 1.0
    return w, t, l, float(p)


def wins_needed(N, z=1.96):
    """Wins (out of N) from which the sign test is significant at 5% (Demsar, 2006)."""
    return int(np.ceil(N / 2 + z * np.sqrt(N) / 2))


def bayes_signed_rank(diff, rope=ROPE, prior=0.5, nsamples=50000, seed=42):
    """Bayesian signed-rank test (Benavoli et al., 2014; tutorial in Benavoli et al., 2017,
    JMLR 18): Dirichlet-process posterior with a pseudo-observation at 0 of weight `prior`.
    diff = A - B. Returns the posterior probabilities (P(B better), P(equivalent), P(A better))
    of the three regions diff < -rope, |diff| <= rope and diff > rope."""
    z = np.asarray(diff, float)
    z = np.concatenate(([0.0], z[np.isfinite(z)]))
    w = np.random.default_rng(seed).dirichlet(np.r_[prior, np.ones(len(z) - 1)], nsamples)
    sums = np.add.outer(z, z)
    left, right = (sums < -2 * rope).astype(float), (sums > 2 * rope).astype(float)
    p_left = ((w @ left) * w).sum(axis=1)
    p_right = ((w @ right) * w).sum(axis=1)
    winner = np.argmax(np.stack([p_left, 1.0 - p_left - p_right, p_right]), axis=0)
    return tuple(float(np.mean(winner == k)) for k in range(3))


def mean_ranks(table):
    """Mean rank of each method over the blocks (rows), 1 = best (highest value)."""
    return table.rank(axis=1, ascending=False).mean()


def friedman(table):
    """Friedman chi-square and p-value over the blocks (rows) of the table."""
    stat, p = stats.friedmanchisquare(*[table[c].values for c in table.columns])
    return float(stat), float(p)


def nemenyi_cd(k, N):
    """Critical difference of the Nemenyi test at alpha = 0.05 for k methods and N blocks."""
    return NEMENYI_Q[k] * np.sqrt(k * (k + 1) / (6.0 * N))


def cd_cliques(ranks, cd):
    """Maximal groups of methods (sorted by rank) whose ranks differ by less than CD, as
    (first, last) positions in the sorted order."""
    r = sorted(ranks.values())
    cliques = []
    for i in range(len(r)):
        j = max(j for j in range(i, len(r)) if r[j] - r[i] < cd)
        if j > i and not any(a <= i and j <= b for a, b in cliques):
            cliques.append((i, j))
    return cliques


def draw_cd(ax, ranks, cd, title=None, fontsize=8, margin=2.6):
    """Draws the critical-difference diagram on the matplotlib axes `ax` (rank 1 = best, at the left)."""
    k = len(ranks)
    order = sorted(ranks, key=ranks.get)
    r = [ranks[m] for m in order]
    cliques = cd_cliques(ranks, cd)
    half = (k + 1) // 2
    ax.set_xlim(-margin, k + margin)
    ax.set_ylim(-0.6 - 0.32 * half - 0.12 * len(cliques), 1.0)
    ax.axis('off')
    ax.plot([1, k], [0, 0], color='black', lw=1)
    for t in range(1, k + 1):
        ax.plot([t, t], [0, 0.08], color='black', lw=1)
        ax.text(t, 0.12, str(t), ha='center', va='bottom', fontsize=fontsize)
    ax.plot([1, 1 + cd], [0.6, 0.6], color='black', lw=1)
    for xx in (1, 1 + cd):
        ax.plot([xx, xx], [0.55, 0.65], color='black', lw=1)
    ax.text(1 + cd / 2, 0.68, f'CD = {cd:.2f}', ha='center', va='bottom', fontsize=fontsize)
    for q, (a, b) in enumerate(cliques):
        y = -0.12 - 0.1 * q
        ax.plot([r[a] - 0.03, r[b] + 0.03], [y, y], color='gray', lw=3, solid_capstyle='butt')
    y0 = -0.3 - 0.1 * len(cliques)
    for idx, m in enumerate(order):
        if idx < half:
            y = y0 - 0.32 * idx
            ax.plot([r[idx], r[idx], 0.6], [0, y, y], color='black', lw=0.8)
            ax.text(0.5, y, f'{m} ({r[idx]:.2f})', ha='right', va='center', fontsize=fontsize)
        else:
            y = y0 - 0.32 * (k - 1 - idx)
            ax.plot([r[idx], r[idx], k + 0.4], [0, y, y], color='black', lw=0.8)
            ax.text(k + 0.5, y, f'({r[idx]:.2f}) {m}', ha='left', va='center', fontsize=fontsize)
    if title:
        ax.set_title(title, fontsize=fontsize + 1)


def plot_cd(ranks, cd, path, title=None):
    """Critical-difference diagram (Demsar, 2006) saved to `path` (rank 1 = best, at the left)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    half = (len(ranks) + 1) // 2
    fig, ax = plt.subplots(figsize=(8, 1.2 + 0.32 * half))
    draw_cd(ax, ranks, cd, title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_cd_grid(panels, path, ncols=2):
    """Several critical-difference diagrams in one image, `panels` = [(ranks, cd, title), ...],
    filled row by row in `ncols` columns (one figure per condition, one panel per metric)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    nrows = -(-len(panels) // ncols)
    half = max((len(r) + 1) // 2 for r, _, _ in panels)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.6 * ncols, (1.5 + 0.34 * half) * nrows), squeeze=False)
    for ax, (ranks, cd, title) in zip(axes.flat, panels):
        draw_cd(ax, ranks, cd, title, fontsize=10, margin=3.0)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis('off')
    fig.tight_layout(h_pad=1.2, w_pad=0.5)
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def cd_figure(tables, path, names=None, ncols=2):
    """One image with a critical-difference diagram per metric, for ONE condition.

    `tables` = {metric label: DataFrame blocks (datasets or replications) x methods, higher is
    better}; rows with a missing value are dropped per metric. Friedman p-values are corrected by
    Holm over the metrics of the figure. Returns {metric: (N, chi2, p_holm, CD, mean ranks)}."""
    names = names or {}
    tabs = {met: t.dropna() for met, t in tables.items()}
    fr = {met: friedman(t) for met, t in tabs.items()}
    adj = dict(zip(fr, holm([p for _, p in fr.values()])))
    out, panels = {}, []
    for met, t in tabs.items():
        k, n = t.shape[1], len(t)
        ranks = mean_ranks(t)
        cd = nemenyi_cd(k, n)
        out[met] = (n, fr[met][0], adj[met], cd, ranks)
        panels.append(({names.get(m, m): v for m, v in ranks.items()}, cd,
                       f'{met}  (N = {n}, Friedman $\\chi^2_F$ = {fr[met][0]:.1f}, $p_{{Holm}}$ = {adj[met]:.3g})'))
    plot_cd_grid(panels, path, ncols)
    return out


def cd_tikz(ranks, cd, names=None, width=9.0):
    """The critical-difference diagram as a TikZ picture (rank 1 = best, at the left)."""
    names = names or {}
    k = len(ranks)
    x = lambda v: (v - 1) / (k - 1) * width
    order = sorted(ranks, key=ranks.get)
    r = [ranks[m] for m in order]
    cliques = cd_cliques(ranks, cd)
    lines = [f'\\draw[thick] (0,0) -- ({width},0);']
    for t in range(1, k + 1):
        lines.append(f'\\draw ({x(t):.3f},0) -- ({x(t):.3f},0.1) node[above,font=\\scriptsize] {{{t}}};')
    lines.append(f'\\draw[|-|] (0,0.75) -- ({x(1 + cd):.3f},0.75) node[midway,above,font=\\scriptsize] '
                 f'{{CD = {cd:.2f}}};')
    for q, (a, b) in enumerate(cliques):
        y = -0.15 - 0.1 * q
        lines.append(f'\\draw[line width=2pt,gray!70] ({x(r[a]) - 0.05:.3f},{y:.2f}) -- ({x(r[b]) + 0.05:.3f},{y:.2f});')
    y0 = -0.3 - 0.1 * len(cliques)
    half = (k + 1) // 2
    for idx, m in enumerate(order):
        name = names.get(m, m)
        if idx < half:
            y = y0 - 0.32 * idx
            lines.append(f'\\draw ({x(r[idx]):.3f},0) |- (-0.3,{y:.2f}) node[left,font=\\scriptsize] '
                         f'{{{name} ({r[idx]:.2f})}};')
        else:
            y = y0 - 0.32 * (k - 1 - idx)
            lines.append(f'\\draw ({x(r[idx]):.3f},0) |- ({width + 0.3},{y:.2f}) node[right,font=\\scriptsize] '
                         f'{{({r[idx]:.2f}) {name}}};')
    return '\\begin{tikzpicture}\n' + '\n'.join(lines) + '\n\\end{tikzpicture}'


def pairwise_comparisons(table, proposed, others, rope=ROPE):
    """Each proposed method against each other method of `others` (a method is never compared
    with itself) over the blocks of `table`: mean difference, Wilcoxon signed-rank p (and Holm
    over all the comparisons), wins/ties/losses with the sign test (and Holm) and the
    probabilities of the Bayesian signed-rank test."""
    rows = []
    for prop in proposed:
        for m in others:
            if m == prop:
                continue
            diff = (table[prop] - table[m]).to_numpy(dtype=float)
            w, t, l, p_sign = sign_test(diff)
            p_other, p_rope, p_prop = bayes_signed_rank(diff, rope)
            rows.append({'proposed': prop, 'other': m, 'delta': float(np.nanmean(diff)),
                         'p_wilcoxon': signed_rank(table[prop], table[m]),
                         'wins': w, 'ties': t, 'losses': l, 'p_sign': p_sign,
                         'P_proposed': p_prop, 'P_equivalent': p_rope, 'P_other': p_other})
    out = pd.DataFrame(rows)
    if len(out):
        out['p_wilcoxon_holm'] = holm(out['p_wilcoxon'])
        out['p_sign_holm'] = holm(out['p_sign'])
    return out
