import os

for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(var, '1')

import random
import sys
import time
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from algorithms import M_GRID, execute, recommend_m
from analysis import (METRICS, SCATTER_AXES, SCATTER_COLORS, SCATTER_MARKERS, SCATTER_PANEL, SCATTER_STYLE,
                      evaluate, rank_sum_tests)
from datasets import SCENARIO, SYNTHETIC, synthetic_dataset


SEED = 42
MC = 100
NREP = 100
ORDER = ['GK', 'FCM', 'FCM-D', 'FCM-S', 'MFCM', 'FCM-MFCM', 'FCM-WD', 'IMFCM']
RULES = {'m1': '1st peak dJ/dm', 'm2': '1st peak d2J/dm2', 'm3': '1st peak d3J/dm3'}
RESULTS = Path(__file__).resolve().parent / 'results' / 'synthetic'


def monte_carlo(indexData, method, parM):
    rows = []
    for i in range(MC):
        dataset, ref, nClusters, dataName = synthetic_dataset(indexData)

        centersMC = np.zeros((NREP, nClusters))
        for c in range(NREP):
            centersMC[c] = random.sample(range(1, len(dataset)), nClusters)

        best = execute(NREP, dataset, centersMC, method, parM)
        rows.append(evaluate(best[1], ref, best[2]) + [best[0]])
    return pd.DataFrame(rows, columns=METRICS + ['J'])


def run_performance(task):
    method, indexData = task
    start = time.time()
    np.random.seed(SEED)
    random.seed(SEED)
    df = monte_carlo(indexData, method, 2)
    path = RESULTS / 'performance' / indexData / f'{method}.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return f'{method} on {indexData}', time.time() - start


def run_sensitivity(indexData):
    start = time.time()
    np.random.seed(SEED)
    random.seed(SEED)
    for m in M_GRID:
        df = monte_carlo(indexData, 'IMFCM', m)
        path = RESULTS / 'sensitivity' / indexData / f'm_{m:.1f}.csv'
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    return f'IMFCM on {indexData}, {len(M_GRID)} values of m', time.time() - start


def run_pool(function, tasks):
    with Pool(min(len(tasks), os.cpu_count()), maxtasksperchild=1) as pool:
        for k, (name, seconds) in enumerate(pool.imap_unordered(function, tasks), start=1):
            print(f'[{k}/{len(tasks)}] {name}: {seconds:.0f} s', flush=True)


def mean_sd(x):
    return f'{x.mean():.4f} ({x.std():.4f})'


def p_text(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'


def performance_tables():
    out = RESULTS / 'performance'
    runs = {(d, a): pd.read_csv(out / d / f'{a}.csv') for d in SYNTHETIC for a in ORDER}
    competitors = ORDER[:-1]
    summary = []

    for metric in METRICS:
        table, tests = [], []
        wtl = {a: {'+': 0, '~': 0, '-': 0} for a in competitors}
        for d in SYNTHETIC:
            imfcm = runs[(d, 'IMFCM')][metric].to_numpy()
            res = rank_sum_tests(imfcm, {a: runs[(d, a)][metric].to_numpy() for a in competitors})
            row = {'Dataset': d, 'Scenario': SCENARIO[d]}
            test_row = {'Dataset': d, 'Scenario': SCENARIO[d]}
            for a in ORDER:
                x = runs[(d, a)][metric]
                row[a] = mean_sd(x)
                record = {'Dataset': d, 'Algorithm': a, 'Metric': metric, 'Mean': x.mean(), 'SD': x.std()}
                if a != 'IMFCM':
                    p, z, s = res[a]
                    row[a] += s
                    test_row[a] = f'{p_text(p)} ({z:.2f}){s}'
                    wtl[a][s] += 1
                    record.update({'p_Holm': p, 'z': z, 'Result': s})
                summary.append(record)
            table.append(row)
            tests.append(test_row)
        table.append({'Dataset': 'W/T/L', 'Scenario': '',
                      **{a: f"{wtl[a]['+']}/{wtl[a]['~']}/{wtl[a]['-']}" for a in competitors}, 'IMFCM': '--'})
        pd.DataFrame(table).to_csv(out / f'{metric.lower()}.csv', index=False)
        pd.DataFrame(tests).to_csv(out / f'wilcoxon_{metric.lower()}.csv', index=False)

    pd.DataFrame(summary).to_csv(out / 'summary.csv', index=False)


def scatter_panel(ax, data, labels, x_idx, y_idx):
    names = SCATTER_AXES if data.shape[1] <= 3 else [f"$x_{{{i + 1}}}$" for i in range(data.shape[1])]
    for k, label in enumerate(np.unique(labels)):
        mask = labels == label
        ax.scatter(data[mask, x_idx], data[mask, y_idx], s=14,
                   marker=SCATTER_MARKERS[k % len(SCATTER_MARKERS)],
                   c=SCATTER_COLORS[k % len(SCATTER_COLORS)],
                   edgecolors="black", linewidths=0.3, alpha=0.75, label=f"Class {k + 1}")
    ax.set_xlabel(names[x_idx])
    ax.set_ylabel(names[y_idx])


def plot_scatter(synthetic, data_ref, save_path):
    synthetic = np.asarray(synthetic)
    data_ref = np.asarray(data_ref)
    pairs = list(combinations(range(synthetic.shape[1]), 2))
    cols = min(3, len(pairs))
    rows = -(-len(pairs) // cols)
    n_classes = len(np.unique(data_ref))
    legend_cols = n_classes if cols > 1 else min(2, n_classes)
    legend_height = 0.13 + 0.2 * -(-n_classes // legend_cols)

    with plt.rc_context(SCATTER_STYLE):
        fig, axes = plt.subplots(rows, cols, figsize=(cols * SCATTER_PANEL, rows * SCATTER_PANEL + legend_height),
                                 squeeze=False)
        for ax, (x_idx, y_idx) in zip(axes.flat, pairs):
            scatter_panel(ax, synthetic, data_ref, x_idx, y_idx)
        for ax in axes.flat[len(pairs):]:
            ax.remove()

        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=legend_cols, frameon=False,
                   bbox_to_anchor=(0.5, 1.0), markerscale=1.6, handletextpad=0.2, columnspacing=1.0)
        fig.tight_layout(rect=(0, 0, 1, 1 - legend_height / fig.get_figheight()))
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)


def plot_scenario(samples, save_path):
    # 2D datasets share rows of three panels; each 3D dataset fills a row with its pairwise projections
    flat = [d for d in samples if samples[d][0].shape[1] == 2]
    rows = [[(d, (0, 1)) for d in flat[i:i + 3]] for i in range(0, len(flat), 3)]
    rows += [[(d, pair) for pair in combinations(range(3), 2)] for d in samples if samples[d][0].shape[1] == 3]
    n_classes = max(len(np.unique(ref)) for _, ref in samples.values())
    legend_height = 0.33
    row_height = SCATTER_PANEL + 0.3

    with plt.rc_context(SCATTER_STYLE):
        fig = plt.figure(figsize=(3 * SCATTER_PANEL, len(rows) * row_height + legend_height))
        grid = fig.add_gridspec(len(rows), 6)
        for r, row in enumerate(rows):
            start = 3 - len(row)
            panels = [d for d, _ in row]
            for k, (d, (x_idx, y_idx)) in enumerate(row):
                ax = fig.add_subplot(grid[r, start + 2 * k:start + 2 * k + 2])
                scatter_panel(ax, *samples[d], x_idx, y_idx)
                if k == panels.index(d) + panels.count(d) // 2:
                    ax.annotate(d, xy=(0.5, 0), xycoords=ax.xaxis.label, xytext=(0, -5),
                                textcoords='offset points', ha='center', va='top', fontsize=10)
                if len(np.unique(samples[d][1])) == n_classes:
                    handles, labels = ax.get_legend_handles_labels()

        fig.legend(handles, labels, loc="upper center", ncol=n_classes, frameon=False,
                   bbox_to_anchor=(0.5, 1.0), markerscale=1.6, handletextpad=0.2, columnspacing=1.0)
        fig.tight_layout(rect=(0, 0, 1, 1 - legend_height / fig.get_figheight()))
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)


def plot_samples():
    samples = {}
    for d in SYNTHETIC:
        np.random.seed(SEED)
        dataset, ref, nClusters, dataName = synthetic_dataset(d)
        samples[d] = (np.asarray(dataset), np.asarray(ref))
        plot_scatter(dataset, ref, RESULTS / 'samples' / f'{d}.png')
    for scenario in sorted(set(SCENARIO.values())):
        plot_scenario({d: samples[d] for d in SYNTHETIC if SCENARIO[d] == scenario},
                      RESULTS / 'samples' / f'scenario_{scenario}.png')


def load_sensitivity(d):
    folder = RESULTS / 'sensitivity' / d
    return {m: pd.read_csv(folder / f'm_{m:.1f}.csv') for m in M_GRID}


def sensitivity_outputs():
    rows = []
    for d in SYNTHETIC:
        runs = load_sensitivity(d)
        df = pd.DataFrame([runs[m].mean() for m in M_GRID])
        df.insert(0, 'm', M_GRID)
        df.insert(0, 'Dataset', d)
        rows.append(df)

        fig = plt.figure(figsize=(12, 6))
        plt.plot(df["m"], df["ARI"], marker='o', label="ARI", color='dodgerblue')
        plt.plot(df["m"], df["NMI"], marker='s', label="NMI", color='darkorange')
        plt.plot(df["m"], df["FR"], marker='^', label="FR", color='green', linestyle='--')
        plt.xlabel("Fuzzifier value $m$", fontsize=14)
        plt.ylabel("Metric value", fontsize=14)
        plt.grid(True, linestyle='--', linewidth=0.5)
        plt.legend(fontsize=12)
        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12)
        plt.tight_layout()
        plt.savefig(RESULTS / 'sensitivity' / f'IMFCM_metrics_{d}.png', dpi=300)
        plt.close(fig)

    pd.concat(rows).to_csv(RESULTS / 'sensitivity' / 'means.csv', index=False)


def plot_derivatives(d, means, rec, path):
    max_ari_m = means.loc[means["ARI"].idxmax(), "m"]
    max_nmi_m = means.loc[means["NMI"].idxmax(), "m"]
    max_fr_m = means.loc[means["FR"].idxmax(), "m"]

    fig, ax1 = plt.subplots(figsize=(12, 6))
    line_j, = ax1.plot(rec["grid"], rec["Jbar"], marker='o', linestyle='-', color='blue', label='Objective function $J$')
    ax1.set_xlabel("Fuzzifier value $m$", fontsize=14)
    ax1.set_ylabel("Objective function $J$", color='blue', fontsize=14)
    ax1.tick_params(axis='y', labelcolor='blue', labelsize=12)
    ax1.tick_params(axis='x', labelsize=12)
    ax1.grid(True, linestyle='--', linewidth=0.5)

    ax2 = ax1.twinx()
    line_d1, = ax2.plot(rec["grid"], rec["d1"], marker='x', linestyle='--', color='red', label='First derivative $dJ/dm$')
    line_d2, = ax2.plot(rec["grid"], rec["d2"], marker='s', linestyle='-.', color='purple', label='Second derivative $d^2J/dm^2$')
    line_d3, = ax2.plot(rec["grid"], rec["d3"], marker='^', linestyle='-', color='brown', label='Third derivative $d^3J/dm^3$')
    ax2.set_ylabel("Derivatives of $J$", color='black', fontsize=14)
    ax2.tick_params(axis='y', labelcolor='black', labelsize=12)

    line_ari = ax1.axvline(max_ari_m, color='green', linestyle=':', label=f'Max ARI at $m={max_ari_m}$')
    line_nmi = ax1.axvline(max_nmi_m, color='orange', linestyle=':', label=f'Max NMI at $m={max_nmi_m}$')
    line_fr = ax1.axvline(max_fr_m, color='deepskyblue', linestyle=':', label=f'Max FR at $m={max_fr_m}$')

    lines = [line_j, line_d1, line_d2, line_d3, line_ari, line_nmi, line_fr]
    ax1.legend(lines, [line.get_label() for line in lines], loc='upper right', fontsize=11)
    fig.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close(fig)


def recommendation_outputs():
    out = RESULTS / 'recommendation'
    out.mkdir(parents=True, exist_ok=True)
    selected, derivatives, runs, means = [], [], {}, {}

    for d in SYNTHETIC:
        runs[d] = load_sensitivity(d)
        means[d] = pd.DataFrame([runs[d][m].mean() for m in M_GRID]).assign(m=M_GRID)
        rec = recommend_m(M_GRID, means[d]['J'].to_numpy())
        selected.append({'Dataset': d, 'Scenario': SCENARIO[d], **{RULES[r]: rec[r] for r in RULES}})
        derivatives.append(pd.DataFrame({'Dataset': d, 'm': rec['grid'], 'Jbar': rec['Jbar'],
                                         'dJ/dm': rec['d1'], 'd2J/dm2': rec['d2'], 'd3J/dm3': rec['d3']}))
        plot_derivatives(d, means[d], rec, out / f'IMFCM_m_all_{d}.png')

    selected = pd.DataFrame(selected)
    selected.to_csv(out / 'm_selected.csv', index=False)
    pd.concat(derivatives).to_csv(out / 'derivatives.csv', index=False)

    summary = []
    for metric in METRICS:
        table = []
        wtl = {r: {'+': 0, '~': 0, '-': 0} for r in RULES.values()}
        for _, sel in selected.iterrows():
            d = sel['Dataset']
            base = runs[d][2.0][metric]
            others = {r: runs[d][sel[r]][metric].to_numpy() for r in RULES.values() if sel[r] != 2.0}
            res = rank_sum_tests(base.to_numpy(), others) if others else {}
            row = {'Dataset': d, 'Scenario': SCENARIO[d], 'm = 2.0': mean_sd(base)}
            for r in RULES.values():
                x = runs[d][sel[r]][metric]
                row[r] = mean_sd(x)
                record = {'Dataset': d, 'Metric': metric, 'Rule': r, 'm': sel[r], 'Mean': x.mean(), 'SD': x.std()}
                if r in res:
                    p, z, s = res[r]
                    s = {'+': '-', '-': '+', '~': '~'}[s]
                    row[r] += s
                    wtl[r][s] += 1
                    record.update({'p_Holm': p, 'z': -z, 'Result': s})
                else:
                    wtl[r]['~'] += 1
                summary.append(record)
            table.append(row)
        table.append({'Dataset': 'W/T/L', 'Scenario': '', 'm = 2.0': '--',
                      **{r: f"{wtl[r]['+']}/{wtl[r]['~']}/{wtl[r]['-']}" for r in RULES.values()}})
        pd.DataFrame(table).to_csv(out / f'm_{metric.lower()}.csv', index=False)

    pd.DataFrame(summary).to_csv(out / 'summary.csv', index=False)


if __name__ == '__main__':
    steps = sys.argv[1:] or ['samples', 'performance', 'sensitivity', 'recommendation']
    for step in steps:
        start = time.time()
        if step == 'samples':
            plot_samples()
        elif step == 'performance':
            run_pool(run_performance, [(a, d) for d in SYNTHETIC for a in ORDER])
            performance_tables()
        elif step == 'sensitivity':
            run_pool(run_sensitivity, SYNTHETIC)
            sensitivity_outputs()
        elif step == 'recommendation':
            recommendation_outputs()
        else:
            raise SystemExit(f'Unknown step: {step}. Use samples, performance, sensitivity and/or recommendation.')
        print(f'{step} finished in {time.time() - start:.0f} s', flush=True)
