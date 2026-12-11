"""Processing time versus clustering performance, per metric.

Used by build_rmfcm_tex.py for the cost-performance analysis of the report:
  * pareto_front: methods not dominated in (lower time, higher performance);
  * tradeoff_figure: one PNG with one panel per metric, x = CPU time (log scale), y = performance
    (oriented so that up is always better), the Pareto front drawn as a step line.

The proposals (RMFCM, Auto-RMFCM) are the only coloured series; the seven competitors share one
neutral ink and are told apart by marker shape (legend) and short direct labels, so identity never
depends on colour alone.
"""
import numpy as np

PROPOSED_STYLE = {'RMFCM': dict(color='#257de0', marker='o'), 'Auto_RMFCM': dict(color='#f47230', marker='*')}
COMPETITOR_MARKERS = ['s', '^', 'v', 'D', 'P', 'X', 'h']
COMPETITOR_INK = '#6b6b6b'
TEXT_INK = '#191919'
AXIS_INK = '#666666'
GRID_INK = '#e6e6e6'
FRONT_INK = '#191919'


def pareto_front(times, perf):
    """Names of the methods that no other method beats in both time (lower) and performance
    (higher), ordered by time. `times` and `perf` are dicts method -> value."""
    names = [m for m in times if np.isfinite(times[m]) and np.isfinite(perf[m])]
    front = []
    for a in names:
        dominated = any(times[b] <= times[a] and perf[b] >= perf[a] and (times[b] < times[a] or perf[b] > perf[a])
                        for b in names if b != a)
        if not dominated:
            front.append(a)
    return sorted(front, key=lambda m: times[m])


def _style(method, competitors):
    if method in PROPOSED_STYLE:
        s = PROPOSED_STYLE[method]
        return dict(color=s['color'], marker=s['marker'], size=150 if s['marker'] == '*' else 70, z=4)
    k = competitors.index(method) % len(COMPETITOR_MARKERS)
    return dict(color=COMPETITOR_INK, marker=COMPETITOR_MARKERS[k], size=46, z=3)


def tradeoff_figure(panels, path, names, competitors, xlabel, ncols=4, extra=None, extra_label=None):
    """panels: list of (title, ylabel, times, perf, perf_err, invert) with times/perf/perf_err dicts
    method -> value (perf_err may be None); `perf` must already be oriented so that higher is better
    unless `invert` is True (then the y axis is flipped, e.g. mean ranks or an error).
    extra: optional list, one (time, perf) per panel or None, drawn as a hollow reference marker
    (e.g. the fixed-lambda grid search with the best grid value)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    n = len(panels)
    nrows = int(np.ceil((n + 1) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 2.85 * nrows), squeeze=False)
    plt.rcParams.update({'font.size': 8})
    for idx, (title, ylabel, times, perf, err, invert) in enumerate(panels):
        ax = axes.flat[idx]
        methods = [m for m in times if np.isfinite(times[m]) and np.isfinite(perf[m])]
        # Pareto front: in oriented terms (higher better); for inverted axes flip the sign.
        sign = -1 if invert else 1
        front = pareto_front(times, {m: sign * perf[m] for m in methods})
        fx, fy = [times[m] for m in front], [perf[m] for m in front]
        ax.step(fx, fy, where='post', color=FRONT_INK, lw=1.0, ls='--', zorder=2)
        for m in methods:
            s = _style(m, competitors)
            if err is not None and np.isfinite(err.get(m, np.nan)):
                ax.errorbar(times[m], perf[m], yerr=err[m], fmt='none', ecolor=s['color'], elinewidth=0.8,
                            alpha=0.7, zorder=s['z'] - 1)
            ax.scatter(times[m], perf[m], s=s['size'], marker=s['marker'], color=s['color'],
                       edgecolors='white', linewidths=0.8, zorder=s['z'])
            if m in front:
                ax.scatter(times[m], perf[m], s=s['size'] * 2.6, marker='o', facecolors='none',
                           edgecolors=FRONT_INK, linewidths=0.7, zorder=s['z'] - 1)
            # RMFCM is labelled on the left, so that it does not collide with the Auto-RMFCM (often close).
            left = m == 'RMFCM'
            ax.annotate(names.get(m, m), (times[m], perf[m]), xytext=(-5 if left else 4, 3), textcoords='offset points',
                        fontsize=6, color=TEXT_INK, zorder=5, ha='right' if left else 'left')
        if extra is not None and extra[idx] is not None:
            tx, py = extra[idx]
            ax.scatter(tx, py, s=60, marker='D', facecolors='none', edgecolors=PROPOSED_STYLE['RMFCM']['color'],
                       linewidths=1.2, zorder=4)
            ax.annotate('Grade', (tx, py), xytext=(4, -9), textcoords='offset points', fontsize=6, color=TEXT_INK)
        ax.set_xscale('log')
        if invert:
            ax.invert_yaxis()
        ax.set_title(title, fontsize=9, color=TEXT_INK)
        ax.set_ylabel(ylabel, fontsize=8, color=AXIS_INK)
        ax.set_xlabel(xlabel, fontsize=8, color=AXIS_INK)
        ax.grid(True, color=GRID_INK, lw=0.6)
        ax.tick_params(colors=AXIS_INK, labelsize=7)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        for sp in ('left', 'bottom'):
            ax.spines[sp].set_color('#bdbdbd')
        ax.margins(x=0.18, y=0.12)

    # Legend in the first free slot; any other free slot is hidden.
    for ax in axes.flat[n:]:
        ax.axis('off')
    order = competitors + [m for m in PROPOSED_STYLE]
    handles = []
    for m in order:
        s = _style(m, competitors)
        handles.append(Line2D([], [], ls='none', marker=s['marker'], color=s['color'], markeredgecolor='white',
                              markersize=11 if s['marker'] == '*' else 7, label=names.get(m, m)))
    handles.append(Line2D([], [], ls='--', color=FRONT_INK, lw=1.0, marker='o', markerfacecolor='none',
                          markersize=9, label='Fronteira de Pareto'))
    if extra is not None:
        handles.append(Line2D([], [], ls='none', marker='D', markerfacecolor='none',
                              markeredgecolor=PROPOSED_STYLE['RMFCM']['color'], markersize=7,
                              label=extra_label or 'Grade'))
    axes.flat[n].legend(handles=handles, loc='center', frameon=False, fontsize=7.5, labelcolor=TEXT_INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
