"""Builds the LaTeX report of the RMFCM / Auto-RMFCM experiments from the standard outputs.

    python build_rmfcm_tex.py --source RMFCM_Auto_RMFCM_novos_experimentos.tex [--out file.tex]

Reads the results written by the usual experiment scripts:
  * synthetic: results/<id>/<method>.txt, ids 47-50 (scenarios S1-S4),
    from experiment_synthetic_parallel.py;
  * real: results_real/<METHOD>/idXXX.txt, from
    experiment_real_datasets_parallel.py (9 preprocessing conditions of the study).
Keeps the theoretical part of the source document (sections RMFCM and Auto-RMFCM,
unchanged) and rewrites the protocol and the result sections. The source may be the
output itself (the theory is copied as it is).

The real-data results are analyzed separately in each of the 9 preprocessing conditions
(never pooled over conditions): Friedman, Nemenyi critical-difference diagrams (TikZ),
wins/ties/losses with the sign test and Wilcoxon (Holm within the condition) and the
Bayesian signed-rank test. Main analysis: complete datasets without categorical
variables; appendix: all complete datasets. In the reference condition P9 it also writes the
partition and cluster interpretation indices of the proposals (Section 4 of Pimentel & de Souza,
2016, adapted in methods/RMFCM.py), read from results_real/interpretation/<METHOD>_P9.json, which
interpretation_real.py writes. The real-data Nemenyi diagrams are drawn as PNG,
one image per condition with the six metrics, in figuras/ next to the output .tex
(cd_sem_categoricas_P<k>.png, cd_todas_P<k>.png), and included with \\includegraphics; that
folder must travel with the .tex (e.g. uploaded to Overleaf with it).
"""
import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import statistical_tests as st
import time_performance as tp
from experiment_real import RESULTS_DIR as REAL_DIR, study_conditions
from experiment_synthetic import RESULTS_DIR as SYN_DIR

SCRIPT_DIR = Path(__file__).resolve().parent
COMPETITORS = ['FCM_D', 'FCM_S', 'GK', 'FCM', 'MFCM', 'FCM_MFCM', 'FCM_WD']
PROPOSED = ['RMFCM', 'Auto_RMFCM']
MAIN = COMPETITORS + PROPOSED
GRID_SYN = [1e-4, 3e-4, 6e-4, 1e-3, 1.5e-3, 2e-3, 3e-3, 1e-2, 0.03, 0.05, 0.1, 0.3]
GRID_REAL = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
SCENARIOS = {47: 'S1', 48: 'S2', 49: 'S3', 50: 'S4'}
EXCLUDED_REAL = {18: 'Nursery', 24: 'Adult', 33: 'Optical Digits', 34: 'Pen Digits', 37: 'Landsat Satellite', 47: 'Dry Bean'}
NAMES = {'FCM_D': 'FCM-D', 'FCM_S': 'FCM-S', 'GK': 'GK', 'FCM': 'FCM', 'MFCM': 'MFCM', 'FCM_MFCM': 'FCM-MFCM',
         'FCM_WD': 'FCM-WD', 'RMFCM': 'RMFCM', 'Auto_RMFCM': 'Auto-RMFCM'}
SHORT = {**NAMES, 'RMFCM': 'RM', 'Auto_RMFCM': 'Auto', 'FCM_MFCM': 'F-MFCM'}
# Real-data metrics (all: higher is better): crisp ARI and NMI, and the fuzzy FR, FARI, FJ and FS.
REAL_METRICS = [('ARI', 'mean_ari'), ('NMI', 'mean_nmi'), ('FR', 'mean_fr'), ('FARI', 'mean_fari'),
                ('FJ', 'mean_fjaccard'), ('FS', 'mean_fsilhouette')]
REAL_COLS = [col for _, col in REAL_METRICS]
# Completeness requires the external metrics. The fuzzy silhouette (internal index) is undefined
# when the partition has a single cluster; it is analyzed on the datasets where every method has it.
EXTERNAL_COLS = [col for col in REAL_COLS if col != 'mean_fsilhouette']
ROPE = st.ROPE         # region of practical equivalence of the Bayesian signed-rank test
NEMENYI_Q = st.NEMENYI_Q
holm, signed_rank, sign_test, bayes_signed_rank = st.holm, st.signed_rank, st.sign_test, st.bayes_signed_rank
# Synthetic metrics: (label, column, direction); E_V is an error (lower is better).
SYN_METRICS = [('ARI', 'ARI', 1), ('NMI', 'NMI', 1), ('FR', 'FR', 1), ('FARI', 'FARI', 1), ('FJ', 'FJaccard', 1),
               ('FS', 'FSilhouette', 1), ('EV', 'EV', -1)]


def grid_name(lam):
    return 'RMFCM' if np.isclose(lam, 1e-3) else f'RMFCM_{lam:g}'


def label(method):
    if method == 'RMFCM':
        return 'RMFCM ($\\lambda=0.001$)'
    if method.startswith('RMFCM_'):
        return f'RMFCM ($\\lambda={float(method[6:]):g}$)'
    return NAMES[method]


def ci(values):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return (float(v.mean()) if len(v) else np.nan), np.nan
    return float(v.mean()), float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def sci(p):
    if not np.isfinite(p):
        return '--'
    if p >= 1e-3:
        return f'{p:.4f}'
    mant, exp = f'{p:.3e}'.split('e')
    return f'${mant}\\times10^{{{int(exp)}}}$'


def table(caption, lab, header, rows, align, size='\\scriptsize'):
    return (f'\\begin{{table}}[htbp]\n\\centering\n{size}\n\\caption{{{caption}}}\n\\label{{{lab}}}\n'
            f'\\begin{{tabular}}{{{align}}}\n\\toprule\n{header} \\\\\n\\midrule\n' + '\n'.join(rows) +
            '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')


def longtable(caption, lab, header, rows, align):
    return ('\\begingroup\n\\scriptsize\n\\setlength{\\tabcolsep}{2.5pt}\n'
            f'\\begin{{longtable}}{{{align}}}\n\\caption{{{caption}}}\\label{{{lab}}}\\\\\n\\toprule\n{header} \\\\\n'
            f'\\midrule\n\\endfirsthead\n\\toprule\n{header} \\\\\n\\midrule\n\\endhead\n\\bottomrule\n\\endfoot\n'
            + '\n'.join(rows) + '\n\\end{longtable}\n\\endgroup\n')


def section_between(lines, start, end):
    i = next(k for k, l in enumerate(lines) if l.startswith(start))
    j = next(k for k, l in enumerate(lines) if k > i and l.startswith(end))
    return ''.join(lines[i:j])


# ---------------------------------------------------------------------------
# Synthetic
# ---------------------------------------------------------------------------

def load_synthetic():
    rows = []
    methods = MAIN + [grid_name(l) for l in GRID_SYN if grid_name(l) != 'RMFCM']
    for sid, name in SCENARIOS.items():
        for m in methods:
            path = SYN_DIR / str(sid) / f'{m}.txt'
            if path.exists():
                df = pd.read_csv(path, sep='\t')
                df['scenario'], df['method'], df['rep'] = name, m, range(len(df))
                rows.append(df)
    return pd.concat(rows, ignore_index=True)


def synthetic_section(df, S):
    configs = COMPETITORS + [grid_name(l) for l in GRID_SYN] + ['Auto_RMFCM']
    reps = int(df.groupby(['scenario', 'method']).size().min())
    S['reps'] = reps
    cell = lambda m, s, met: ci(df[(df.scenario == s) & (df.method == m)][met])
    out = []
    for met, title, lower in [('ARI', 'Adjusted Rand Index (ARI)', False), ('FR', 'Rand difuso (FR)', False),
                              ('NMI', 'Informação mútua normalizada (NMI)', False),
                              ('EV', 'Erro de recuperação dos protótipos $E_V$', True),
                              ('FARI', 'ARI difuso (FARI)', False), ('FJaccard', 'Jaccard difuso (FJ)', False),
                              ('FSilhouette', 'Silhueta difusa (FS)', False)]:
        # Bold: the best mean among the main methods and every main method statistically tied
        # with it (Wilcoxon signed-rank against the best, paired by replication, Holm over the others, 5%).
        best = {}
        for s in SCENARIOS.values():
            vals = {m: cell(m, s, met)[0] for m in MAIN}
            top = (min if lower else max)(vals, key=vals.get)
            sample = lambda m: df[(df.scenario == s) & (df.method == m)].sort_values('rep')[met].to_numpy(float)
            others = [m for m in MAIN if m != top]
            adj = holm([signed_rank(sample(top), sample(m)) for m in others])
            best[s] = {top} | {m for m, q in zip(others, adj) if not q < 0.05}
        rows = []
        for m in configs:
            parts = [label(m)]
            for s in SCENARIOS.values():
                mu, h = cell(m, s, met)
                txt = f'{mu:.4f}$\\pm${h:.4f}'
                if m in best[s]:
                    txt = f'\\textbf{{{txt}}}'
                if m == 'Auto_RMFCM' and met == 'ARI':
                    lam = df[(df.scenario == s) & (df.method == m)]['lambda'].mean()
                    txt = f'\\shortstack[r]{{{txt}\\\\({lam:.6f})}}'
                parts.append(txt)
            rows.append(' & '.join(parts) + ' \\\\')
        out.append(table(f'{title} nas {reps} réplicas (média $\\pm$ margem do IC 95\\%). Em negrito, o melhor '
                         f'método principal e os que não diferem dele (Wilcoxon signed-rank pareado pela réplica, Holm, 5\\%).', f'tab:s-{met}',
                         'Método & S1 & S2 & S3 & S4', rows, 'lrrrr'))
        if met in ('FR', 'EV', 'FJaccard'):
            out.append('\\clearpage\n')
    S['mean'] = {(m, s, met): cell(m, s, met)[0] for m in configs for s in SCENARIOS.values()
                 for met in ['ARI', 'NMI', 'FR', 'EV', 'FARI', 'FJaccard', 'FSilhouette']}

    # Sensitivity figure
    colors = ['blue!75!black', 'teal!80!black', 'orange!90!black', 'violet!80!black']
    plots = []
    for s, col in zip(SCENARIOS.values(), colors):
        pts = ' '.join(f'({l:g},{cell(grid_name(l), s, "ARI")[0]:.6f}) +- (0,{cell(grid_name(l), s, "ARI")[1]:.6f})'
                       for l in GRID_SYN)
        lam = df[(df.scenario == s) & (df.method == 'Auto_RMFCM')]['lambda'].mean()
        mu, h = cell('Auto_RMFCM', s, 'ARI')
        plots.append(f'\\addplot+[color={col},mark=*,mark size=1.6pt,thick,error bars/.cd,y dir=both,y explicit] '
                     f'coordinates {{{pts}}};\n\\addlegendentry{{{s} (fixo)}}\n'
                     f'\\addplot+[color={col},only marks,mark=star,mark size=4pt,error bars/.cd,y dir=both,y explicit] '
                     f'coordinates {{({lam:.10f},{mu:.6f}) +- (0,{h:.6f})}};\n\\addlegendentry{{{s} (auto)}}')
    out.append('\\clearpage\n\\begin{figure}[htbp]\n\\centering\n\\begin{tikzpicture}\n\\begin{axis}[width=.94\\textwidth,'
               'height=6.5cm,xmode=log,log basis x=10,xlabel={$\\lambda$},ylabel={ARI},ymin=-0.05,ymax=1,grid=major,'
               'grid style={gray!15},legend columns=2,legend style={at={(.5,-.22)},anchor=north,font=\\small},'
               'tick label style={font=\\small}]\n' + '\n'.join(plots) + '\n\\end{axis}\n\\end{tikzpicture}\n'
               '\\caption{Sensibilidade ao fator de regularização. As estrelas mostram a média de $\\lambda$ automático e '
               'a média de ARI; as barras verticais são IC de 95\\% entre as réplicas. A estrela não representa uma '
               'execução com $\\lambda$ fixo igual à média.}\n\\label{fig:sensitivity}\n\\end{figure}\n')
    return '\n'.join(out)


def synthetic_comparison(df, S):
    out, paired, rows, raw = [], {}, [], []
    for s in SCENARIOS.values():
        get = lambda m: df[(df.scenario == s) & (df.method == m)].sort_values('rep')['ARI'].to_numpy()
        means = {m: get(m).mean() for m in COMPETITORS}
        best = max(means, key=means.get)
        auto, fixed = get('Auto_RMFCM'), get('RMFCM')
        lam_m, lam_h = ci(df[(df.scenario == s) & (df.method == 'Auto_RMFCM')]['lambda'])
        dbm, dbh = ci(auto - get(best))
        dfm, dfh = ci(auto - fixed)
        paired[s] = {'best': best, 'lam': lam_m, 'db': dbm, 'df': dfm}
        rows.append(f'{s} & {NAMES[best]} & 0.001 & {lam_m:.6f}$\\pm${lam_h:.6f} & {dbm:.4f}$\\pm${dbh:.4f} & '
                    f'{dfm:.4f}$\\pm${dfh:.4f} \\\\')
    S['paired'] = paired
    out.append(table('Regularização automática e diferenças de ARI (IC 95\\%, pareadas pela réplica). $\\Delta_b$: Auto '
                     'menos o concorrente de maior ARI médio; $\\Delta_f$: Auto menos RMFCM com $\\lambda=10^{-3}$.',
                     'tab:paired',
                     'Cenário & Concorrente & $\\lambda_f$ & $\\bar\\lambda$ (Auto) & $\\Delta_b$ & $\\Delta_f$', rows,
                     'lrrrrr'))
    cd_figs, summary_tab, app_tab = synthetic_stats(df, S)
    out += [summary_tab] + cd_figs
    S['syn_app'] = app_tab

    configs = COMPETITORS + [grid_name(l) for l in GRID_SYN] + ['Auto_RMFCM']
    rows, times = [], {}
    for m in configs:
        rows.append(label(m) + ' & ' + ' & '.join(
            f'{df[(df.scenario == s) & (df.method == m)]["time"].mean() * 1000:.1f}' for s in SCENARIOS.values()) + ' \\\\')
    grid, speed = [], []
    for s in SCENARIOS.values():
        g = sum(df[(df.scenario == s) & (df.method == grid_name(l))]['time'].mean() for l in GRID_SYN) * 1000
        a = df[(df.scenario == s) & (df.method == 'Auto_RMFCM')]['time'].mean() * 1000
        grid.append(g)
        speed.append(g / a)
        times[s] = g / a
    S['speedup'] = times
    rows.append('\\midrule\nTotal da grade & ' + ' & '.join(f'{v:.1f}' for v in grid) + ' \\\\')
    rows.append('Speedup (grade/Auto) & ' + ' & '.join(f'{v:.2f}' for v in speed) + ' \\\\')
    out.append(table('Tempos médios de CPU (ms) por réplica, incluindo as 100 inicializações. Speedup em vezes. A grade '
                     'compreende 12 valores de $\\lambda$.', 'tab:s-time', 'Método & S1 & S2 & S3 & S4', rows, 'lrrrr'))
    return '\n'.join(out)


def _spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return np.nan, np.nan
    rho, p = stats.spearmanr(x[ok], y[ok])
    return float(rho), float(p)


def _front_txt(front):
    return ', '.join(SHORT[m] for m in front)


def _rho_txt(rho, p):
    return '--' if not np.isfinite(rho) else f'{rho:+.2f} ({p:.3f})'


def synthetic_tradeoff(df, S):
    """Processing time versus performance in each scenario and metric. Between methods: mean CPU time
    per replication against the mean metric of the nine main methods (Spearman over the methods and
    Pareto front in lower time / better metric), with the fixed-lambda grid as a reference (its total
    time and the best grid value, an oracle chosen with the labels). Within methods: Spearman, over
    the replications, between the time and the metric of each method (Holm over all the tests)."""
    grid = [grid_name(l) for l in GRID_SYN]
    figs, rows, info = [], [], {}
    within = []
    for s in SCENARIOS.values():
        sub = df[df.scenario == s]
        by = {m: sub[sub.method == m].sort_values('rep') for m in set(MAIN) | set(grid)}
        t = {m: float(by[m]['time'].mean()) for m in MAIN}
        tgrid = float(sum(by[g]['time'].mean() for g in grid))
        panels, extra = [], []
        for lab, col, sign in SYN_METRICS:
            mean = {m: ci(by[m][col]) for m in MAIN}
            perf, err = {m: mean[m][0] for m in MAIN}, {m: mean[m][1] for m in MAIN}
            invert = sign < 0
            gvals = {g: float(by[g][col].mean()) for g in grid}
            gbest = (min if invert else max)(gvals.values())
            panels.append((lab, lab + (' (menor = melhor)' if invert else ''), t, perf, err, invert))
            extra.append((tgrid, gbest))
            oriented = {m: sign * perf[m] for m in MAIN}
            front = tp.pareto_front(t, oriented)
            rho, p = _spearman([t[m] for m in MAIN], [oriented[m] for m in MAIN])
            info[(s, lab)] = {'front': front, 'rho': rho, 'p': p, 'grid_gain': sign * (gbest - perf['Auto_RMFCM']),
                              'perf': perf}
            rows.append(f'{s} & {lab} & {_rho_txt(rho, p)} & {_front_txt(front)} \\\\')
            for m in MAIN:
                r_, p_ = _spearman(by[m]['time'], sign * by[m][col])
                within.append({'s': s, 'lab': lab, 'm': m, 'rho': r_, 'p': p_})
        info[s] = {'t': t, 'tgrid': tgrid}
        fig_name = f'tempo_desempenho_{s}.png'
        tp.tradeoff_figure(panels, FIG_DIR / fig_name, SHORT, COMPETITORS, 'Tempo de CPU por réplica (s, log)',
                           ncols=4, extra=extra, extra_label='Grade: tempo total, melhor $\\lambda$')
        figs.append('\\begin{figure}[htbp]\n\\centering\n'
                    f'\\includegraphics[width=\\textwidth]{{{FIG_SUBDIR}/{fig_name}}}\n'
                    f'\\caption{{Tempo de CPU por réplica (100 inicializações, escala logarítmica) e desempenho médio nas '
                    f'{S["reps"]} réplicas do cenário {s}, um painel por métrica; as barras verticais são IC de 95\\%. '
                    f'Em $E_V$ o eixo vertical é invertido, de modo que, em todos os painéis, cima e esquerda são melhores. '
                    f'A linha tracejada liga a fronteira de Pareto dos nove métodos principais (métodos circulados: nenhum '
                    f'outro é ao mesmo tempo mais rápido e melhor). O losango vazado é a busca na grade de '
                    f'{len(GRID_SYN)} valores de $\\lambda$: soma dos tempos e melhor valor médio da grade, escolhido com '
                    f'os rótulos (oráculo), apenas como referência.}}\n\\label{{fig:tp-{s}}}\n\\end{{figure}}\n')
    w = pd.DataFrame(within)
    ok = w.p.notna()
    w.loc[ok, 'p_holm'] = holm(w.loc[ok, 'p'].to_numpy())
    S['syn_trade'], S['syn_within'] = info, w

    table_ = longtable(
        'Tempo e desempenho entre os nove métodos principais, por cenário e métrica. $\\rho$: correlação de Spearman '
        'entre o tempo médio de CPU e o desempenho médio dos métodos (em $E_V$, com o sinal trocado, de modo que '
        '$\\rho>0$ significa que os métodos mais lentos são os melhores em todas as métricas), com o valor $p$ sem '
        'correção entre parênteses ($k=9$ pontos). Fronteira de Pareto: métodos que nenhum outro supera ao mesmo tempo '
        'em tempo e desempenho, do mais rápido ao mais lento.', 'tab:s-tradeoff',
        'Cenário & Métrica & $\\rho$ ($p$) & Fronteira de Pareto', rows, 'llrl')

    cell = lambda r: ('--' if not np.isfinite(r.rho) else
                      (f'\\textbf{{{r.rho:+.2f}}}' if r.p_holm < 0.05 else f'{r.rho:+.2f}'))
    wrows = []
    for s in SCENARIOS.values():
        for lab, _, _ in SYN_METRICS:
            sub = w[(w.s == s) & (w.lab == lab)].set_index('m')
            wrows.append(f'{s} & {lab} & ' + ' & '.join(cell(sub.loc[m]) for m in MAIN) + ' \\\\')
    within_tab = longtable(
        f'Correlação de Spearman, ao longo das {S["reps"]} réplicas, entre o tempo de CPU de cada método e o seu '
        'desempenho (em $E_V$, com o sinal trocado; $\\rho>0$: réplicas mais demoradas com melhor desempenho). Negrito: '
        f'significativa a 5\\% após Holm nas {int(ok.sum())} correlações definidas; --: métrica ou tempo constante.',
        'tab:s-within', 'Cen. & Métr. & ' + ' & '.join(SHORT[m] for m in MAIN), wrows, 'll' + 'r' * len(MAIN))
    return '\n'.join(figs) + '\n' + table_, within_tab


def synthetic_tradeoff_text(S):
    info, w = S['syn_trade'], S['syn_within']
    sc = list(SCENARIOS.values())
    labs = [lab for lab, _, _ in SYN_METRICS]
    ext = [lab for lab in labs if lab != 'FS']
    t = {s: info[s]['t'] for s in sc}
    ratio_rm = ', '.join(f'{s}: {t[s]["Auto_RMFCM"] / t[s]["RMFCM"]:.2f}' for s in sc)
    ratio_fcm = ', '.join(f'{s}: {t[s]["Auto_RMFCM"] / t[s]["FCM"]:.1f}' for s in sc)
    gk = ', '.join(f'{s}: {t[s]["GK"] / t[s]["Auto_RMFCM"]:.1f}' for s in sc)
    slowest = {s: max(t[s], key=t[s].get) for s in sc}
    order = {s: sorted(t[s], key=t[s].get) for s in sc}
    pos_auto = ', '.join(f'{s}: {order[s].index("Auto_RMFCM") + 1}.\\textsuperscript{{o}}' for s in sc)
    on = lambda m, ss, ll: sum(m in info[(s, lab)]['front'] for s in ss for lab in ll)
    nfav = len(ext) * 2
    out = []
    out.append(
        f'As Figuras~\\ref{{fig:tp-S1}}--\\ref{{fig:tp-S4}} relacionam o tempo de CPU por réplica ao desempenho em cada '
        f'métrica, e a Tabela~\\ref{{tab:s-tradeoff}} resume, por cenário e métrica, a correlação entre tempo e '
        f'desempenho dos nove métodos e a fronteira de Pareto. Os tempos são os da Tabela~\\ref{{tab:s-time}}. Na '
        f'ordenação por tempo, o Auto-RMFCM ocupa as posições {pos_auto} entre os nove métodos; o método mais lento é '
        f'{", ".join(sorted({NAMES[v] for v in slowest.values()}))} em todos os cenários, com {gk} vezes o tempo do '
        f'automático. O Auto-RMFCM custa {ratio_fcm} vezes o FCM e, em relação ao RMFCM com $\\lambda$ fixo, a razão de '
        f'tempos é {ratio_rm}: o cálculo de $\\lambda$ por~\\eqref{{eq:auto-lambda}} é desprezível diante das '
        f'inicializações, e a diferença entre os dois reflete o número de iterações até a convergência com cada '
        f'$\\lambda$.')
    out.append(
        f'Nos cenários favoráveis (S1 e S2), o Auto-RMFCM está na fronteira de Pareto em {on("Auto_RMFCM", ["S1", "S2"], ext)} '
        f'e o RMFCM em {on("RMFCM", ["S1", "S2"], ext)} das {nfav} combinações de cenário e métrica externa (ARI, NMI, FR, '
        f'FARI, FJ e $E_V$): nesses casos, os métodos mais rápidos (FCM, FCM-MFCM, FCM-S, MFCM) só são preferíveis se '
        f'o tempo for o critério dominante, pois o ganho de desempenho dos propostos é grande diante de um custo de '
        f'poucas vezes o do FCM. Nos controles (S3 e S4), o Auto-RMFCM está na fronteira em '
        f'{on("Auto_RMFCM", ["S3", "S4"], ext)} e o RMFCM em {on("RMFCM", ["S3", "S4"], ext)} das {nfav} combinações, e '
        f'as distâncias adaptativas (FCM-S, FCM-D, FCM-WD) obtêm desempenho superior com tempo igual ou menor; o '
        f'GK, além de mais lento, está na fronteira em {on("GK", sc, labs)} das {len(sc) * len(labs)} combinações. Em FS, '
        f'índice interno, a fronteira é ' + '; '.join(f'{s}: {_front_txt(info[(s, "FS")]["front"])}' for s in sc) +
        ': o FCM euclidiano, o mais rápido, tem também a maior silhueta, coerente com a leitura da FS como medida de '
        'compacidade e não de recuperação da estrutura.')
    rhos = [(info[(s, lab)]['rho'], info[(s, lab)]['p']) for s in sc for lab in ext]
    npos = sum(r > 0 for r, _ in rhos if np.isfinite(r))
    nsig = sum(p < 0.05 for _, p in rhos if np.isfinite(p))
    gain = ', '.join(f'{s}: {info[(s, "ARI")]["grid_gain"]:+.4f}' for s in sc)
    spd = ', '.join(f'{s}: {info[s]["tgrid"] / t[s]["Auto_RMFCM"]:.1f}' for s in sc)
    gk_best = sum(max(info[(s, lab)]['perf'], key=lambda m: info[(s, lab)]['perf'][m] * sign) == 'GK'
                  for s in sc for lab, _, sign in SYN_METRICS if lab != 'FS')
    trend = ('predominantemente positivas: os métodos mais rápidos (FCM e FCM-MFCM, que coincidem com $p=2$) são '
             'também os de pior recuperação' if npos > len(rhos) / 2 else
             'predominantemente negativas: os métodos mais lentos tendem a recuperar pior a estrutura')
    out.append(
        f'Entre os métodos, das {len(rhos)} correlações de Spearman nas métricas externas, {npos} são positivas e '
        f'{nsig} têm $p<0.05$ sem correção, com $k=9$ pontos. As associações são {trend}, mas a relação não é '
        f'monotônica: o GK, o mais lento, ' + (f'é o melhor método em {gk_best} das {len(rhos)} combinações'
                                                    if gk_best else 'não é o melhor método em nenhuma combinação') +
        f', e entre os '
        f'métodos de custo intermediário a ordenação de desempenho muda com o cenário. O custo adicional só se '
        f'traduz em desempenho no regime de dispersões para o qual cada método foi desenhado. A busca na grade de '
        f'$\\lambda$ custa {spd} vezes o Auto-RMFCM, e a diferença entre o melhor ARI da grade, escolhido com os rótulos '
        f'e portanto inalcançável na prática, e o ARI do automático é {gain}. Nos cenários favoráveis, a calibração '
        f'automática obtém praticamente o desempenho do oráculo por cerca de um décimo do custo da busca; nos '
        f'controles, nem a busca completa alcança os concorrentes adaptativos (Figuras~\\ref{{fig:tp-S3}} '
        f'e~\\ref{{fig:tp-S4}}).')
    ok = w.dropna(subset=['p_holm'])
    sig = ok[ok.p_holm < 0.05]
    big = ok.loc[ok.rho.abs().idxmax()]
    sp = sig[sig.m.isin(PROPOSED)]
    prop_txt = ('Para os propostos, nenhuma dessas correlações é significativa: as réplicas que demoram mais não '
                'produzem partições sistematicamente melhores nem piores.' if sp.empty else
                'Para os propostos, são significativas: ' + '; '.join(
                    f'{NAMES[r.m]}, {r.lab}, {r.s} ($\\rho={r.rho:+.2f}$)' for r in sp.itertuples()) +
                '; nas demais combinações, as réplicas que demoram mais não produzem partições sistematicamente '
                'melhores nem piores.')
    out.append(
        f'Dentro de cada método, ao longo das réplicas (Tabela~\\ref{{tab:s-within}}, no Apêndice), '
        f'{len(sig)} das {len(ok)} correlações entre tempo e desempenho são significativas após Holm'
        + (f' ({sum(sig.rho > 0)} positivas e {sum(sig.rho < 0)} negativas)' if len(sig) else '') +
        f', e a de maior módulo é $\\rho={big.rho:+.2f}$ ({NAMES[big.m]}, {big.lab}, {big.s}). {prop_txt} Como as '
        f'inicializações são as mesmas, o tempo de uma réplica reflete principalmente o número de iterações que a '
        f'amostra exige até a convergência.')
    return '\n\n'.join(out)


def real_tradeoff(dc, conds, S):
    """Time versus performance in each condition (never pooled), datasets without categorical variables:
    geometric mean of the CPU time over the datasets (the times differ by orders of magnitude between
    datasets) against the mean rank of each metric, with the Pareto front and Spearman over the nine
    methods; and a per-dataset comparison of the times of the Auto-RMFCM and the RMFCM."""
    gmean = lambda v: float(np.exp(np.log(np.clip(np.asarray(v, float), 1e-3, None)).mean()))
    grid = [grid_name(l) for l in GRID_REAL]
    figs, rows, srows, info = [], [], [], {}
    for c in conds:
        P = COND_SHORT[c]
        g = dc[dc.condition == c]
        tt = g.pivot(index='id', columns='method', values='mean_time')
        panels = []
        for met, col in REAL_METRICS:
            ids = metric_table(dc, c, col).index
            t = {m: gmean(tt.loc[ids, m]) for m in MAIN}
            rank = S['cond'][c]['rank'][met]
            panels.append((f'{met} ($N={len(ids)}$)', 'Posto médio (1 = melhor)', t, rank, None, True))
            front = tp.pareto_front(t, {m: -rank[m] for m in MAIN})
            rho, p = _spearman([t[m] for m in MAIN], [-rank[m] for m in MAIN])
            info[(c, met)] = {'front': front, 'rho': rho, 'p': p}
            rows.append(f'{P} & {met} & {_rho_txt(rho, p)} & {_front_txt(front)} \\\\')
        t_all = {m: gmean(tt[m]) for m in MAIN}
        tgrid = gmean(tt[grid].sum(axis=1))
        ratio = tt['RMFCM'] / tt['Auto_RMFCM']
        faster = int((tt['Auto_RMFCM'] < tt['RMFCM']).sum())
        order = sorted(t_all, key=t_all.get)
        info[c] = {'t': t_all, 'tgrid': tgrid, 'faster': faster, 'n': len(tt), 'ratio': float(ratio.median()),
                   'pos': order.index('Auto_RMFCM') + 1, 'pos_rm': order.index('RMFCM') + 1, 'fastest': order[0]}
        srows.append(f'{P} & {len(tt)} & ' + ' & '.join(f'{t_all[m]:.2f}' for m in MAIN) +
                     f' & {tgrid:.1f} & {faster} & {ratio.median():.1f} \\\\')
        fig_name = f'tempo_desempenho_sem_categoricas_{P}.png'
        tp.tradeoff_figure(panels, FIG_DIR / fig_name, SHORT, COMPETITORS,
                           'Tempo de CPU, média geométrica (s, log)', ncols=4)
        figs.append('\\begin{figure}[htbp]\n\\centering\n'
                    f'\\includegraphics[width=\\textwidth]{{{FIG_SUBDIR}/{fig_name}}}\n'
                    f'\\caption{{Tempo e desempenho na condição {P} ({cond_tt(c)}), bases sem variáveis categóricas, um '
                    f'painel por métrica: média geométrica entre as bases do tempo de CPU das 200 inicializações (escala '
                    f'logarítmica) e posto médio da métrica entre os nove métodos (eixo invertido: cima e esquerda são '
                    f'melhores). A linha tracejada liga a fronteira de Pareto (métodos circulados). $N$: bases em que a '
                    f'métrica é definida para todos os métodos.}}\n\\label{{fig:tp-{P}}}\n\\end{{figure}}\n')
    S['real_trade'] = info
    speed = table(
        'Tempo de CPU por condição nas bases sem variáveis categóricas: média geométrica entre as bases do tempo das '
        '200 inicializações (s), por método e para a grade (soma dos cinco valores fixos de $\\lambda$ em cada base); '
        'número de bases em que o Auto-RMFCM é mais rápido que o RMFCM ($\\lambda=10^{-3}$) e mediana, entre as bases, '
        'da razão de tempos RMFCM/Auto.', 'tab:r-speed',
        'Cond. & $N$ & ' + ' & '.join(SHORT[m] for m in MAIN) + ' & Grade & Auto $<$ RM & RM/Auto',
        srows, 'lr' + 'r' * (len(MAIN) + 3), '\\tiny')
    trade = longtable(
        'Tempo e desempenho entre os nove métodos, por condição e métrica, nas bases sem variáveis categóricas. '
        '$\\rho$: correlação de Spearman entre a média geométrica do tempo e o desempenho (posto médio com o sinal '
        'trocado; $\\rho>0$: os métodos mais lentos são os de melhor posto), com o valor $p$ sem correção ($k=9$). '
        'Fronteira de Pareto: métodos que nenhum outro supera ao mesmo tempo em tempo e posto, do mais rápido ao mais '
        'lento.', 'tab:r-tradeoff', 'Cond. & Métrica & $\\rho$ ($p$) & Fronteira de Pareto', rows, 'llrl')
    return figs, speed, trade


def real_tradeoff_text(S, conds):
    info = S['real_trade']
    p9 = conds[-1]
    mets = [met for met, _ in REAL_METRICS]
    ext = [met for met in mets if met != 'FS']
    pos = ', '.join(f'{COND_SHORT[c]}: {info[c]["pos"]}' for c in conds)
    fastest = [c for c in conds if info[c]['fastest'] == 'Auto_RMFCM']
    ratio = ', '.join(f'{COND_SHORT[c]}: {info[c]["ratio"]:.1f}' for c in conds)
    faster = ', '.join(f'{COND_SHORT[c]}: {info[c]["faster"]}/{info[c]["n"]}' for c in conds)
    lam_hi = sum(S['lam_cond'][c]['med'] > REF_LAMBDA for c in conds)
    on = lambda m, cc, mm: sum(m in info[(c, met)]['front'] for c in cc for met in mm)
    nall = len(conds) * len(ext)
    rhos = [(info[(c, met)]['rho'], info[(c, met)]['p']) for c in conds for met in ext]
    npos = sum(r > 0 for r, _ in rhos if np.isfinite(r))
    nneg = sum(r < 0 for r, _ in rhos if np.isfinite(r))
    nsig = sum(p < 0.05 for _, p in rhos if np.isfinite(p))
    front9 = {met: _front_txt(info[(p9, met)]['front']) for met in ext}
    out = []
    out.append(
        f'As Figuras~\\ref{{fig:tp-P1}}--\\ref{{fig:tp-P9}} relacionam, em cada condição, o tempo de CPU ao posto médio '
        f'em cada métrica, e as Tabelas~\\ref{{tab:r-speed}} e~\\ref{{tab:r-tradeoff}} resumem os tempos, a correlação '
        f'entre tempo e desempenho e a fronteira de Pareto. Como o tempo varia em ordens de grandeza entre as bases, '
        f'usa-se a média geométrica entre as bases, que não é dominada pelas maiores, em vez da soma da '
        f'Tabela~\\ref{{tab:r-times}}. Na ordenação por esse tempo, o Auto-RMFCM ocupa as posições {pos} entre os nove '
        f'métodos, e é o mais rápido em {len(fastest)} das {len(conds)} condições'
        + (f' ({", ".join(COND_SHORT[c] for c in fastest)})' if fastest else '') +
        f'. Ele é mais rápido que o RMFCM com $\\lambda=10^{{-3}}$ na maioria das bases ({faster}), com mediana da razão '
        f'RMFCM/Auto de {ratio}. A mediana de $\\lambda_A$ excede $10^{{-3}}$ em {lam_hi} das {len(conds)} condições '
        f'(Tabela~\\ref{{tab:r-lamsum}}); um $\\lambda$ maior aproxima o critério do FCM, que converge em menos '
        f'iterações, o que é uma explicação plausível, mas não verificada, pois os arquivos de resultados não '
        f'registram o número de iterações. O GK é o mais lento em todas as condições.')
    out.append(
        f'Na fronteira de Pareto, nas métricas externas (ARI, NMI, FR, FARI e FJ), o Auto-RMFCM aparece em '
        f'{on("Auto_RMFCM", conds, ext)} das {nall} combinações de condição e métrica, o RMFCM em '
        f'{on("RMFCM", conds, ext)}, o FCM em {on("FCM", conds, ext)} e o GK em {on("GK", conds, ext)}. A presença do '
        f'Auto-RMFCM decorre sobretudo do seu baixo custo: em várias condições com PCA, ele é o mais rápido e entra na '
        f'fronteira mesmo sem ter o melhor posto, ao passo que os concorrentes adaptativos de melhor posto a completam '
        f'com custo maior. O RMFCM com $\\lambda$ fixo é, em geral, dominado: custa mais que o Auto-RMFCM sem '
        f'compensar com posto melhor de forma consistente. Na condição sem PCA ({COND_SHORT[p9]}), a fronteira é '
        + '; '.join(f'{met}: {front9[met]}' for met in ext) + '.')
    trend = ('os métodos mais lentos tendem a ter postos piores, ao contrário dos sintéticos' if nneg > npos else
             'os métodos mais lentos tendem a ter postos melhores')
    out.append(
        f'Entre os métodos, das {len(rhos)} correlações de Spearman nas métricas externas, {npos} são positivas e '
        f'{nneg} negativas, e {nsig} têm $p<0.05$ sem correção: {trend}, mas a associação é fraca na maior parte das '
        f'condições e métricas, e não há relação monotônica entre custo e desempenho; o método mais caro (GK) ' + (
            f'tem o menor posto em {gk_top} das {nall} combinações' if (gk_top := sum(
                min(S['cond'][c]['rank'][met], key=S['cond'][c]['rank'][met].get) == 'GK' for c in conds for met in ext))
            else 'não tem o menor posto em nenhuma combinação') + '. Não se estima a correlação entre '
        f'tempo e desempenho dentro de cada método ao longo das bases, pois ali o tempo é determinado principalmente '
        f'por $n$, $p$ e $c$, que também alteram a dificuldade do agrupamento. Em resumo, nos dados reais o '
        f'Auto-RMFCM é uma opção de baixo custo cujo desempenho depende da condição, e não um compromisso que troque '
        f'tempo por desempenho; quando um concorrente adaptativo tem posto melhor, o custo adicional em relação ao '
        f'automático é de poucas vezes, inferior ao da busca na grade de $\\lambda$.')
    return '\n\n'.join(out)


def synthetic_stats(df, S):
    """Per scenario, with the replications as blocks (the samples are the same for every
    method): CD diagrams of the 9 main methods for each metric, and, for each proposed method
    against each other method, Wilcoxon signed-rank (Holm), wins/ties/losses with the sign test
    (Holm) and the Bayesian signed-rank test, as for the real data."""
    figs, allrows = [], []
    k = len(MAIN)
    for s in SCENARIOS.values():
        panels = []
        for lab, col, sign in SYN_METRICS:
            tab = (df[(df.scenario == s) & df.method.isin(MAIN)]
                   .pivot(index='rep', columns='method', values=col)[MAIN] * sign).dropna()
            N = len(tab)
            cd = st.nemenyi_cd(k, N)
            ranks = st.mean_ranks(tab)
            stat, p = st.friedman(tab)
            S.setdefault('syn_rank', {})[(s, lab)] = ranks.to_dict()
            panels.append(f'\\textbf{{{lab}}} (Friedman $\\chi^2_F={stat:.1f}$, $p={sci(p).strip("$")}$)\\\\[2pt]\n'
                          + '\\scalebox{0.8}{' + st.cd_tikz(ranks.to_dict(), cd, SHORT) + '}')
            pc = st.pairwise_comparisons(tab, PROPOSED, COMPETITORS + ['RMFCM'])
            pc.insert(0, 'metric', lab)
            pc.insert(0, 'scenario', s)
            if sign < 0:
                pc['delta'] = -pc['delta']          # report E_V as proposed minus other, in E_V units
            allrows.append(pc)
        figs.append('\\begin{figure}[p]\n\\centering\n' + '\n\\par\\medskip\n'.join(panels) +
                    f'\n\\caption{{Diagramas de diferença crítica no cenário {s} (Nemenyi, $\\alpha=0.05$, $k={k}$, '
                    f'$N={N}$ réplicas como blocos), sobre os postos por réplica (1 = melhor, à esquerda; em $E_V$, '
                    f'menor erro = melhor posto). Métodos ligados por uma barra cinza não diferem pelo teste de '
                    f'Nemenyi.}}\n\\label{{fig:cd-{s}}}\n\\end{{figure}}\n')
    res = pd.concat(allrows, ignore_index=True)
    res['p_wilcoxon_holm'] = holm(res['p_wilcoxon'])
    res['p_sign_holm'] = holm(res['p_sign'])
    S['syn_tests'] = res

    # Summary: per scenario and metric, how many of the other methods each proposal beats,
    # is equivalent to or loses to, by the Bayesian test (posterior > 0.95) and by Wilcoxon (Holm 5%).
    rows = []
    for s in SCENARIOS.values():
        for lab, _, _ in SYN_METRICS:
            cells = []
            for prop in PROPOSED:
                r = res[(res.scenario == s) & (res.metric == lab) & (res.proposed == prop)]
                bw = int((r.P_proposed > 0.95).sum()); be = int((r.P_equivalent > 0.95).sum())
                bl = int((r.P_other > 0.95).sum())
                ww = int(((r.p_wilcoxon_holm < 0.05) & (r.delta * (1 if lab != 'EV' else -1) > 0)).sum())
                wl = int(((r.p_wilcoxon_holm < 0.05) & (r.delta * (1 if lab != 'EV' else -1) < 0)).sum())
                cells += [f'{bw}/{be}/{bl}', f'{ww}/{wl}']
            rows.append(f'{s} & {lab} & ' + ' & '.join(cells) + ' \\\\')
    summary = longtable(
        'Resumo das comparações par a par nos sintéticos (réplicas pareadas como blocos). Para cada método proposto, '
        'o número de outros métodos (sete concorrentes e, para o Auto, também o RMFCM) que ele supera, aos quais é '
        'praticamente equivalente e pelos quais é superado segundo o teste bayesiano signed-rank (probabilidade a '
        f'posteriori $>0.95$, ROPE $={ROPE}$; em $E_V$, ROPE na unidade do erro; M/E/P: melhor, equivalente, pior), e o número de diferenças '
        'significativas a favor e contra pelo Wilcoxon signed-rank com Holm a 5\\%. Os detalhes estão na '
        'Tabela~\\ref{tab:s-pairwise}.', 'tab:s-summary',
        'Cenário & Métrica & RM: Bayes M/E/P & RM: Wilc. +/$-$ & Auto: Bayes M/E/P & Auto: Wilc. +/$-$', rows, 'llrrrr')

    def bold3(vals):
        top = max(vals)
        return ' & '.join(f'\\textbf{{{v:.2f}}}' if v == top else f'{v:.2f}' for v in vals)

    app = longtable(
        f'Comparações par a par nos sintéticos: diferença média (proposto menos outro; em $E_V$, negativa = menor '
        f'erro do proposto), Wilcoxon signed-rank com Holm nas {len(res)} comparações, vitórias/empates/derrotas '
        f'nas réplicas (empate em três casas) com o teste dos sinais (Holm) e probabilidades a posteriori do teste '
        f'bayesiano signed-rank (proposto melhor, equivalente, outro melhor).', 'tab:s-pairwise',
        'Cen. & Métr. & Prop. & Outro & $\\Delta$ & $p^W_{Holm}$ & V/E/D & $p^S_{Holm}$ & $P_+$ & $P_=$ & $P_-$',
        [f'{r.scenario} & {r.metric} & {SHORT[r.proposed]} & {SHORT[r.other]} & {r.delta:+.4f} & '
         f'{sci(r.p_wilcoxon_holm)} & {r.wins}/{r.ties}/{r.losses} & {sci(r.p_sign_holm)} & '
         + bold3([r.P_proposed, r.P_equivalent, r.P_other]) + ' \\\\' for r in res.itertuples()],
        'llllrrrrrrr')
    return figs, summary, app


def synthetic_text(S):
    mean = S['mean']
    notes = {
        'S1': 'O grupo majoritário tem variância em $X$ 400 vezes superior à de $Y$. A coordenada de baixa dispersão é '
              'discriminante, enquanto a componente euclidiana isolada tende a dividir o grupo alongado.',
        'S2': 'A estrutura é análoga quanto à inversão de dispersões, mas as variâncias absolutas, a separação e as '
              'proporções são diferentes.',
        'S3': 'A geometria homogênea entre grupos favorece a ponderação global: a variável de menor dispersão separa as '
              'classes e a variável alongada pode receber menor peso em todo o conjunto. O Auto-RMFCM não aprende essa '
              'ponderação e a calibração marginal inclui a dispersão intergrupo em $Y$.',
        'S4': 'O desbalanceamento não basta para justificar a proposta. As razões de variâncias são próximas entre grupos '
              'e a relevância global das variáveis pode ser capturada por uma única métrica diagonal.',
    }
    out = []
    for s in SCENARIOS.values():
        p = S['paired'][s]
        b = p['best']
        out.append(
            f'\\paragraph{{{s}.}} O Auto-RMFCM obteve ARI {mean[("Auto_RMFCM", s, "ARI")]:.4f}, FR '
            f'{mean[("Auto_RMFCM", s, "FR")]:.4f}, NMI {mean[("Auto_RMFCM", s, "NMI")]:.4f}, FARI '
            f'{mean[("Auto_RMFCM", s, "FARI")]:.4f}, FJ {mean[("Auto_RMFCM", s, "FJaccard")]:.4f} e FS '
            f'{mean[("Auto_RMFCM", s, "FSilhouette")]:.4f}, com '
            f'$\\bar\\lambda={p["lam"]:.6f}$. O RMFCM com a referência fixa $\\lambda=0.001$ obteve ARI '
            f'{mean[("RMFCM", s, "ARI")]:.4f}, FR {mean[("RMFCM", s, "FR")]:.4f} e NMI {mean[("RMFCM", s, "NMI")]:.4f}. '
            f'O melhor concorrente pelo ARI foi {NAMES[b]} ({mean[(b, s, "ARI")]:.4f}). Os erros de protótipos do '
            f'automático, do RMFCM fixo e do concorrente foram {mean[("Auto_RMFCM", s, "EV")]:.4f}, '
            f'{mean[("RMFCM", s, "EV")]:.4f} e {mean[(b, s, "EV")]:.4f}, respectivamente. A busca completa custou '
            f'{S["speedup"][s]:.2f} vezes o tempo do automático. {notes[s]}')
    out.append(
        '\\paragraph{FCM-MFCM.} Com $p=2$ e $\\eta=0.5$, a dissimilaridade híbrida do FCM-MFCM vale '
        '$(1-\\eta)d_{ijk}+\\eta\\,d_{i\\ell k}=\\frac12\\sum_j d_{ijk}$ nas duas variáveis; o método coincide, portanto, '
        'com o FCM euclidiano nos quatro cenários, a menos da constante de estabilização.')
    out.append(
        '\\paragraph{Síntese dos sintéticos.} Os dois cenários favoráveis combinam heterogeneidade extrema entre '
        'variáveis, inversão de dispersão relativa entre grupos e uma classe minoritária. O desempenho nos controles '
        'impede atribuir a vantagem somente ao desbalanceamento ou alongamento. A hipótese é que pertinências específicas '
        'por indivíduo, grupo e variável, regularizadas por uma associação global, sejam úteis quando a relevância espacial '
        'não é bem representada por pesos uniformes ou por uma única métrica diagonal. Os quatro cenários são demonstrações '
        'de regimes selecionados exploratoriamente, não um teste causal isolando cada fator. A '
        'Figura~\\ref{fig:sensitivity} mostra que a regularização não possui relação monotônica com o ARI; seus extremos '
        'recuperam comportamentos próximos ao MFCM ou ao FCM. Não houve seleção de partição por índice externo durante as '
        'inicializações. A silhueta difusa é a exceção nos cenários favoráveis: por ser um índice interno de compacidade '
        'e separação euclidianas, ela favorece partições que cortam o grupo alongado em regiões compactas, justamente o '
        'erro que a proposta evita; por isso a FS não mede recuperação da estrutura verdadeira e é lida separadamente '
        'das métricas externas.')
    return '\n\n'.join(out)


def scatter_figure():
    from datasets_synthetic import selectDataset
    panels = []
    for sid, name in SCENARIOS.items():
        np.random.seed(42)
        X, ref, _, _, centers = selectDataset(sid)
        pts = []
        for g, style in [(0, 'mark=*,mark size=.85pt,color=blue!65!black,opacity=.65'),
                         (1, 'mark=triangle*,mark size=.85pt,color=orange!90!black,opacity=.65')]:
            pts.append(f'\\addplot+[only marks,{style}] coordinates {{' +
                       ' '.join(f'({x:.5f},{y:.5f})' for x, y in X[ref == g]) + '};')
        c = ' '.join(f'({x:g},{y:g})' for x, y in centers)
        panels.append(f'\\nextgroupplot[title={{{name}}}]\n' + '\n'.join(pts) +
                      f'\n\\addplot+[only marks,mark=x,mark size=3pt,very thick,black] coordinates {{{c}}};')
    return ('\\begin{figure}[htbp]\n\\centering\n\\begin{tikzpicture}\n\\begin{groupplot}[group style={group size=2 by 2,'
            'horizontal sep=1.1cm,vertical sep=1.5cm,x descriptions at=edge bottom},width=.46\\textwidth,height=3.65cm,'
            'xmin=-24,xmax=25,ymin=-4,ymax=8,grid=major,grid style={gray!15},xlabel={$x_1$},ylabel={$x_2$},'
            'tick label style={font=\\scriptsize},title style={font=\\small},label style={font=\\small}]\n' +
            '\n'.join(panels) + '\n\\end{groupplot}\n\\end{tikzpicture}\n\\caption{Primeira réplica de cada cenário '
            '(semente 42), sem seleção por desempenho. Círculos azuis e triângulos laranja representam os grupos '
            'verdadeiros; cruzes indicam centros populacionais. Os limites e as escalas de cada eixo são iguais entre '
            'painéis.}\n\\label{fig:synthetic}\n\\end{figure}\n')


# ---------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------

COND_SHORT = {}
# Real-data CD figures: PNG files in a folder next to the output .tex (set by build()).
FIG_SUBDIR = 'figuras'
FIG_DIR = SCRIPT_DIR / FIG_SUBDIR
FIG_TAG = {'cont': 'sem_categoricas', 'all': 'todas'}


def load_real():
    frames = []
    methods = MAIN + [grid_name(l) for l in GRID_REAL if grid_name(l) != 'RMFCM']
    for m in methods:
        for path in sorted((REAL_DIR / m).glob('id[0-9][0-9][0-9].txt')):
            if int(path.stem[2:]) in EXCLUDED_REAL:
                continue
            frames.append(pd.read_csv(path, sep='\t'))
    df = pd.concat(frames, ignore_index=True)
    conds = [c for c, _ in study_conditions()]
    for k, c in enumerate(conds):
        COND_SHORT[c] = f'P{k + 1}'
    return df, conds


def dataset_dims(ids):
    import datasets_real
    import experiment_real_datasets_parallel as edp
    paths = edp.local_cache_paths()
    dims = {}
    for i in ids:
        with contextlib.redirect_stdout(io.StringIO()):
            datasets_real._RAW_CACHE[i] = edp.load_raw(i, paths.get(i, (None, 0))[0])
            X, ref, c, name = datasets_real.selectDataset(i, None)
        # (n, p after encoding, c, number of categorical variables of the raw data)
        cat = datasets_real._RAW_CACHE[i][1]
        dims[i] = (np.asarray(X).shape[0], np.asarray(X).shape[1], c, 0 if cat is None else cat.shape[1])
    return dims


def cond_tt(c):
    return '\\texttt{' + c.replace('_', '\\_') + '}'


def metric_table(d, c, col):
    # dataset x method for condition c; datasets with the metric undefined for some method are dropped
    piv = d[(d.condition == c) & d.method.isin(MAIN)].pivot(index='id', columns='method', values=col)
    return piv.reindex(columns=MAIN).dropna()


def cond_block(d, c, tag, desc):
    """Analysis of ONE preprocessing condition c on the datasets of d (no pooling over conditions):
    Friedman and mean ranks, Nemenyi critical-difference diagrams, wins/ties/losses with the sign
    test and Wilcoxon (Holm within the condition), and the Bayesian signed-rank test."""
    P = COND_SHORT[c]
    suf = f'{tag}-{P}'
    N = int(d.id.nunique())
    res = {'N': N, 'rank': {}, 'n': {}, 'fried': {}, 'best': {}, 'cd': {}}
    pivs = {met: metric_table(d, c, col) for met, col in REAL_METRICS}
    out = {}

    fr = []
    for met, _ in REAL_METRICS:
        piv = pivs[met]
        stat, p = stats.friedmanchisquare(*[piv[m].values for m in MAIN])
        ranks = piv.rank(axis=1, ascending=False).mean()
        r3 = piv.round(3)
        top = r3.eq(r3.max(axis=1), axis=0).sum()
        fr.append((met, len(piv), stat, p, ranks, top))
    adj = holm([r[3] for r in fr])
    rows, rows_b = [], []
    for (met, n, stat, p, ranks, top), a in zip(fr, adj):
        res['rank'][met], res['n'][met], res['fried'][met] = ranks.to_dict(), n, (stat, a)
        res['best'][met] = top.to_dict()
        res['cd'][met] = st.nemenyi_cd(len(MAIN), n)
        lo = ranks.min()
        rows.append(f'{met} & {n} & {stat:.1f} & {sci(a)} & ' + ' & '.join(
            f'\\textbf{{{ranks[m]:.2f}}}' if np.isclose(ranks[m], lo) else f'{ranks[m]:.2f}' for m in MAIN) + ' \\\\')
        hi = top.max()
        rows_b.append(f'{met} & {n} & & & ' + ' & '.join(
            f'\\textbf{{{int(top[m])}}}' if top[m] == hi else str(int(top[m])) for m in MAIN) + ' \\\\')
    out['rank'] = table(
        f'Condição {P} ({cond_tt(c)}), {N} bases {desc}. Parte superior: teste de Friedman, com correção de Holm nas '
        f'seis métricas desta condição, e postos médios dos nove métodos (1 = melhor; negrito: menor posto). Parte '
        f'inferior: número de bases em que cada método tem o maior valor, com três casas decimais (empates contam para '
        f'todos os empatados). $N$: bases em que a métrica é definida para todos os métodos.',
        f'tab:rank-{suf}', 'Métrica & $N$ & $\\chi^2_F$ & $p_{Holm}$ & ' + ' & '.join(SHORT[m] for m in MAIN),
        rows + ['\\midrule', '\\multicolumn{' + str(4 + len(MAIN)) + '}{l}{\\emph{Bases com o maior valor}} \\\\'] + rows_b,
        'lrrr' + 'r' * len(MAIN))

    k = len(MAIN)
    fig_name = f'cd_{FIG_TAG[tag]}_{P}.png'
    st.cd_figure(pivs, FIG_DIR / fig_name, SHORT)
    out['cd'] = ('\\begin{figure}[htbp]\n\\centering\n'
                 f'\\includegraphics[width=\\textwidth]{{{FIG_SUBDIR}/{fig_name}}}\n'
                 f'\\caption{{Diagramas de diferença crítica de Nemenyi na condição {P} ({cond_tt(c)}), {N} bases {desc}, '
                 f'um painel por métrica '
                 f'($\\alpha=0.05$, $q_{{0.05}}={NEMENYI_Q[k]:.3f}$, $k={k}$; 1 = melhor, à esquerda). Métodos ligados '
                 f'por uma barra cinza não diferem pelo teste de Nemenyi. O resultado de um par depende dos demais métodos '
                 f'incluídos~\\cite{{benavoli2016}}; as conclusões par a par usam Wilcoxon, o teste dos sinais e o teste '
                 f'bayesiano.}}\n\\label{{fig:cd-{suf}}}\n\\end{{figure}}\n')

    pairs = [(prop, m) for prop in PROPOSED for m in COMPETITORS + ([] if prop == 'RMFCM' else ['RMFCM'])]
    comp = []
    for met, _ in REAL_METRICS:
        piv = pivs[met]
        for prop, m in pairs:
            diff = (piv[prop] - piv[m]).to_numpy()
            w, t, l, ps = sign_test(diff)
            comp.append({'met': met, 'prop': prop, 'other': m, 'delta': float(diff.mean()),
                         'pw': signed_rank(piv[prop], piv[m]), 'w': w, 't': t, 'l': l, 'ps': ps,
                         'bayes': bayes_signed_rank(diff)})
    for key, src in [('pw_h', 'pw'), ('ps_h', 'ps')]:
        for r, a in zip(comp, holm([r[src] for r in comp])):
            r[key] = a
    res['comp'] = comp
    look = {(r['met'], r['prop'], r['other']): r for r in comp}

    def cell(r):
        mark = ''
        if r['ps_h'] < 0.05:
            mark += '*'
        if r['pw_h'] < 0.05:
            mark += '\\dagger'
        return f'{r["w"]}/{r["t"]}/{r["l"]}' + (f'$^{{{mark}}}$' if mark else '')

    rows = [f'{SHORT[prop]} & {SHORT[m]} & ' + ' & '.join(cell(look[(met, prop, m)]) for met, _ in REAL_METRICS) + ' \\\\'
            for prop, m in pairs]
    rows.insert(len(COMPETITORS) + 1, '\\midrule')
    need = st.wins_needed(N)
    out['wtl'] = table(
        f'Condição {P} ({cond_tt(c)}), {N} bases {desc}: vitórias/empates/derrotas (V/E/D) do proposto contra cada '
        f'método, base a base (empate: igualdade em três casas decimais). $^{{*}}$: teste dos sinais de '
        f'Dem\\v{{s}}ar~\\cite{{demsar2006}} significativo a 5\\% após Holm; $^{{\\dagger}}$: Wilcoxon signed-rank '
        f'significativo a 5\\% após Holm (Holm sobre as {len(comp)} comparações desta condição, separadamente para cada '
        f'teste). O sentido é o da maioria (V$>$D: a favor do proposto). Com $N={N}$, o teste dos sinais exige cerca de '
        f'{need} vitórias.', f'tab:wtl-{suf}', 'Proposto & Contra & ' + ' & '.join(met for met, _ in REAL_METRICS),
        rows, 'll' + 'c' * len(REAL_METRICS))

    def bcell(r):
        pc, pe, pp = r['bayes']
        v = [pp, pe, pc]
        top = max(v)
        return '/'.join(f'\\textbf{{{x:.2f}}}' if x == top and x > 0.95 else f'{x:.2f}' for x in v)

    rows = [f'{SHORT[prop]} & {SHORT[m]} & ' + ' & '.join(bcell(look[(met, prop, m)]) for met, _ in REAL_METRICS) + ' \\\\'
            for prop, m in pairs]
    rows.insert(len(COMPETITORS) + 1, '\\midrule')
    out['bayes'] = table(
        f'Condição {P} ({cond_tt(c)}), {N} bases {desc}: teste bayesiano signed-rank~\\cite{{benavoli2017}}, com região '
        f'de equivalência prática $|\\Delta|\\le{ROPE}$ e prior de Dirichlet com pseudo-observação em zero (peso 0.5). '
        f'Cada célula: $P$(proposto melhor)/$P$(equivalentes)/$P$(outro melhor); negrito quando a maior probabilidade '
        f'supera 0.95.', f'tab:bayes-{suf}', 'Proposto & Contra & ' + ' & '.join(met for met, _ in REAL_METRICS),
        rows, 'll' + 'c' * len(REAL_METRICS), '\\tiny')
    return out, res


def cond_text(res, P, desc):
    """Short description of one condition, for the text."""
    parts = []
    for met in ['ARI', 'NMI', 'FR']:
        r = res['rank'][met]
        order = sorted(r, key=r.get)
        best_c = min(COMPETITORS, key=r.get)
        parts.append(f'{met}: Auto-RMFCM {r["Auto_RMFCM"]:.2f} ({order.index("Auto_RMFCM") + 1}.\\textsuperscript{{o}}), '
                     f'RMFCM {r["RMFCM"]:.2f} ({order.index("RMFCM") + 1}.\\textsuperscript{{o}}), melhor concorrente '
                     f'{NAMES[best_c]} {r[best_c]:.2f}')
    fr = res['fried']
    sigf = [met for met, _ in REAL_METRICS if fr[met][1] < 0.05]
    nsf = [met for met, _ in REAL_METRICS if fr[met][1] >= 0.05]
    txt = (f'Em {P}, os postos médios foram: ' + '; '.join(parts) +
           f'. Com $N={res["N"]}$ e $k=9$, a diferença crítica de Nemenyi é {res["cd"]["ARI"]:.2f}. O teste de Friedman, '
           f'com Holm nas seis métricas, ' + (f'rejeita a igualdade dos nove métodos em {", ".join(sigf)}' if sigf else
                                              'não rejeita a igualdade dos nove métodos em nenhuma métrica') +
           (f' e não a rejeita em {", ".join(nsf)} ($p_{{Holm}}={sci(fr["ARI"][1]).strip("$")}$ em ARI); nessas métricas, '
            f'a ordenação dos postos é descritiva' if nsf else '') + '. ')
    sig = [r for r in res['comp'] if r['pw_h'] < 0.05 or r['ps_h'] < 0.05]
    good = [f'{r["met"]} contra {NAMES[r["other"]]} ({SHORT[r["prop"]]}, {r["w"]}/{r["t"]}/{r["l"]})' for r in sig if r['delta'] > 0]
    bad = [f'{r["met"]} contra {NAMES[r["other"]]} ({SHORT[r["prop"]]}, {r["w"]}/{r["t"]}/{r["l"]})' for r in sig if r['delta'] < 0]
    txt += ('Diferenças significativas após Holm (Wilcoxon ou sinais) a favor dos propostos: ' +
            ('; '.join(good) if good else 'nenhuma') + '; contra os propostos: ' + ('; '.join(bad) if bad else 'nenhuma') + '.')
    return txt


def real_section(df, conds, S):
    grid = [grid_name(l) for l in GRID_REAL]
    allm = list(dict.fromkeys(COMPETITORS + grid + ['Auto_RMFCM']))
    ok = df.dropna(subset=EXTERNAL_COLS)
    found = sorted(df['id'].unique())
    complete = [i for i in found if len(set(zip(*[ok[ok.id == i][k] for k in ['method', 'condition']]))) ==
                len(allm) * len(conds)]
    names = df.drop_duplicates('id').set_index('id')['dataset'].to_dict()
    S['found'], S['complete'] = len(found), len(complete)
    S['incomplete'] = [names[i] for i in found if i not in complete]
    dims = dataset_dims(found)
    S['inc_fr'], S['inc_fail'] = [], []
    for i in found:
        if i in complete:
            continue
        sub = df[df.id == i]
        if sub['mean_fr'].isna().all():
            S['inc_fr'].append(names[i])
        else:
            have = set(zip(sub.dropna(subset=EXTERNAL_COLS)['method'], sub.dropna(subset=EXTERNAL_COLS)['condition']))
            miss = sorted({(NAMES.get(m, m), COND_SHORT[c]) for m in allm for c in conds if (m, c) not in have})
            S['inc_fail'].append(f'{names[i]} ({", ".join(f"{m} em {c}" for m, c in miss)})')
    d = df[df.id.isin(complete)]
    cont = [i for i in complete if dims[i][3] == 0]
    S['cont_names'] = [names[i] for i in cont]
    S['cont_ids'], S['names'], S['dims'] = cont, names, dims
    S['n_cat'] = len(complete) - len(cont)
    dc = d[d.id.isin(cont)]
    R = {}

    cond_rows = []
    for c in conds:
        prep = dict(study_conditions())[c]
        cond_rows.append(f'{COND_SHORT[c]} & {prep["scaler"]} & {prep["variance"] if prep["variance"] is not None else "sem PCA"} & '
                         f'{"sim" if prep["whiten"] else "não"} \\\\')
    R['conds'] = table('Condições de pré-processamento do estudo real (\\texttt{experiment\\_real.study\\_conditions}). '
                       'A PCA é aplicada ao bloco contínuo após a transformação; o bloco categórico entra codificado em 0/1 '
                       'ou one-hot. Em P9 não há PCA: todas as variáveis entram, com as contínuas padronizadas por z-score.',
                       'tab:conds', 'Condição & Transformação & Componentes & Branqueamento', cond_rows, 'llrl', '\\small')
    R['data'] = longtable(
        f'Caracterização das {len(found)} bases UCI: $n$ objetos, $p$ atributos na escala original (após a codificação '
        'dos categóricos e a remoção de colunas constantes), $c$ classes e número de variáveis categóricas no registro.',
        'tab:real-data', 'Id & Base & $n$ & $p$ & $c$ & Categ. & Completa',
        [f'{i} & {names[i]} & {dims[i][0]} & {dims[i][1]} & {dims[i][2]} & {dims[i][3]} & {"Sim" if i in complete else "Não"} \\\\'
         for i in found], 'rlrrrrr')

    # Per-condition analyses: main = datasets without categorical variables; appendix = all complete datasets
    S['cond'], S['cond_all'] = {}, {}
    R['main'], R['app_all'], R['app_bayes'] = [], [], []
    for c in conds:
        P = COND_SHORT[c]
        blk, res = cond_block(dc, c, 'cont', 'sem variáveis categóricas')
        S['cond'][c] = res
        R['main'].append(f'\\subsubsection{{Condição {P}: {cond_tt(c)}}}\n\\label{{sec:real-{P}}}\n'
                         + cond_text(res, P, 'sem variáveis categóricas') + '\n\n' + blk['rank'] + blk['cd'] + blk['wtl']
                         + '\\clearpage\n')
        R['app_bayes'].append(blk['bayes'])
        blk_a, res_a = cond_block(d, c, 'all', 'completas (com e sem variáveis categóricas)')
        S['cond_all'][c] = res_a
        R['app_all'].append(f'\\subsection{{Condição {P}: {cond_tt(c)}}}\n' + cond_text(res_a, P, 'completas') + '\n\n'
                            + blk_a['rank'] + blk_a['cd'] + blk_a['wtl'] + '\\clearpage\n')

    # Summary of positions per condition (not pooled)
    rows = []
    for c in conds:
        row = [COND_SHORT[c], str(S['cond'][c]['N'])]
        for met in ['ARI', 'NMI', 'FR', 'FARI']:
            r = S['cond'][c]['rank'][met]
            order = sorted(r, key=r.get)
            bc = min(COMPETITORS, key=r.get)
            row += [f'{r["Auto_RMFCM"]:.2f} ({order.index("Auto_RMFCM") + 1})', f'{r["RMFCM"]:.2f} ({order.index("RMFCM") + 1})',
                    f'{SHORT[bc]} {r[bc]:.2f}']
        rows.append(' & '.join(row) + ' \\\\')
    R['summary'] = longtable(
        'Resumo por condição, sem agregação entre condições, nas bases sem variáveis categóricas: posto médio entre os '
        'nove métodos (entre parênteses, a posição de 1 a 9) do Auto-RMFCM e do RMFCM, e o concorrente de menor posto. '
        'Cada linha resume a tabela de postos da condição correspondente.', 'tab:real-summary',
        'Cond. & $N$ & \\multicolumn{3}{c}{ARI} & \\multicolumn{3}{c}{NMI} & \\multicolumn{3}{c}{FR} & \\multicolumn{3}{c}{FARI} \\\\\n'
        ' & & Auto & RM & Melhor conc. & Auto & RM & Melhor conc. & Auto & RM & Melhor conc. & Auto & RM & Melhor conc.',
        rows, 'lr' + 'rrl' * 4)

    # lambda per dataset and condition, and per-condition calibration summary
    lam = d[d.method == 'Auto_RMFCM'].pivot(index='id', columns='condition', values='lambda')[conds]
    cat_mark = {i: '' if i in cont else '$^{c}$' for i in complete}
    fmt = lambda v: '0' if v == 0 else f'{v:.1e}'
    R['lambda'] = longtable(
        'Valor de $\\lambda_A$ do Auto-RMFCM por base e condição (regra restrita às variáveis com MAD positivo). '
        '$^{c}$: base com variáveis categóricas. $\\lambda_A=0$ somente quando todas as variáveis têm MAD nulo.',
        'tab:r-lambda', 'Base & ' + ' & '.join(COND_SHORT[c] for c in conds),
        [f'{names[i]}{cat_mark[i]} & ' + ' & '.join(fmt(lam.loc[i, c]) for c in conds) + ' \\\\' for i in complete],
        'l' + 'r' * len(conds))
    rows, S['lam_cond'] = [], {}
    for c in conds:
        g = dc[dc.condition == c]
        a = g[g.method == 'Auto_RMFCM'].set_index('id')
        f = g[g.method == 'RMFCM'].set_index('id')
        best_grid = g[g.method.isin(grid)].groupby('id')['mean_ari'].max()
        best7 = g[g.method.isin(COMPETITORS)].groupby('id')['mean_ari'].max()
        df_ = a['mean_ari'] - f['mean_ari']
        dg = a['mean_ari'] - best_grid
        db = a['mean_ari'] - best7
        info = {'zero': int((a['lambda'] == 0).sum()), 'med': float(a['lambda'].median()),
                'df': float(df_.mean()), 'ge': int((df_ >= -1e-12).sum()), 'dg': float(dg.mean()),
                'beat': int((db > 1e-12).sum()), 'beat_rm': int((f['mean_ari'] - best7 > 1e-12).sum()), 'n': len(a)}
        S['lam_cond'][c] = info
        rows.append(f'{COND_SHORT[c]} & {info["n"]} & {info["zero"]} & {info["med"]:.1e} & {info["df"]:+.3f} & {info["ge"]} & '
                    f'{info["dg"]:+.3f} & {info["beat"]} & {info["beat_rm"]} \\\\')
    R['lam_sum'] = table(
        'Calibração por condição nas bases sem variáveis categóricas. $z$: bases com $\\lambda_A=0$; mediana de '
        '$\\lambda_A$; $\\Delta_f$: ARI do Auto menos ARI do RMFCM ($\\lambda=10^{-3}$), média entre bases, e número de '
        'bases com $\\Delta_f\\ge0$; $\\Delta_g$: ARI do Auto menos o melhor ARI da grade (oráculo com rótulos); últimas '
        'colunas: bases em que o Auto e o RMFCM superam o maior ARI dos sete concorrentes.', 'tab:r-lamsum',
        'Cond. & $N$ & $z$ & med. $\\lambda_A$ & $\\Delta_f$ & $\\Delta_f\\ge0$ & $\\Delta_g$ & Auto $>$ 7 & RM $>$ 7',
        rows, 'lrrrrrrrr', '\\small')

    rows = []
    for c in conds:
        g = dc[dc.condition == c].groupby('method')['mean_time'].sum()
        gt = g[[m for m in grid]].sum()
        rows.append(f'{COND_SHORT[c]} & ' + ' & '.join(f'{g[m]:.0f}' for m in MAIN) + f' & {gt:.0f} & {gt / g["Auto_RMFCM"]:.1f} \\\\')
    R['times'] = table('Tempo de CPU (s) por condição, somado nas bases sem variáveis categóricas (200 inicializações por '
                       'base). Grade: soma do RMFCM nos cinco valores fixos de $\\lambda$; última coluna: razão Grade/Auto.',
                       'tab:r-times', 'Cond. & ' + ' & '.join(SHORT[m] for m in MAIN) + ' & Grade & Grade/Auto', rows,
                       'l' + 'r' * (len(MAIN) + 2))

    rows = []
    for c in conds:
        g = dc[dc.condition == c].pivot(index='id', columns='method', values='mean_ari')
        for prop in PROPOSED:
            delta = g[prop] - g[COMPETITORS].max(axis=1)
            cells = []
            desc = {'$p$': [dims[i][1] for i in delta.index], '$c$': [dims[i][2] for i in delta.index],
                    '$n$': [dims[i][0] for i in delta.index]}
            for key, v in desc.items():
                rho, p = stats.spearmanr(v, delta)
                cells.append(f'{rho:+.2f} ({p:.3f})')
            if prop == 'Auto_RMFCM':
                rho, p = stats.spearmanr(lam.loc[delta.index, c], delta)
                cells.append(f'{rho:+.2f} ({p:.3f})')
            else:
                cells.append('--')
            rows.append(f'{COND_SHORT[c]} & {SHORT[prop]} & ' + ' & '.join(cells) + ' \\\\')
    R['assoc'] = longtable('Associação exploratória de Spearman, por condição, entre descritores sem rótulos e $\\Delta$ = '
                           'ARI do proposto menos o maior ARI dos sete concorrentes, nas bases sem variáveis categóricas. '
                           'Entre parênteses, o valor $p$ sem correção.', 'tab:assoc',
                           'Cond. & Proposto & $p$ & $c$ & $n$ & $\\lambda_A$', rows, 'llrrrr')

    # Appendix: per-dataset values by condition and metric, and the fixed-lambda grid by condition
    def bold_row(values):
        txt = [f'{v:.3f}' for v in values]
        top = max(float(t) for t in txt)
        return ' & '.join(f'\\textbf{{{t}}}' if float(t) == top else t for t in txt)

    app = []
    for c in conds:
        for met, col in REAL_METRICS:
            piv = d[(d.condition == c) & d.method.isin(MAIN)].pivot(index='id', columns='method', values=col).reindex(columns=MAIN)
            rows = [f'{names[i]}{cat_mark[i]} & ' + (bold_row(piv.loc[i]) if piv.loc[i].notna().all() else
                    ' & '.join('--' if not np.isfinite(v) else f'{v:.3f}' for v in piv.loc[i])) + ' \\\\' for i in piv.index]
            pc = piv.loc[[i for i in piv.index if i in cont]].dropna()
            rows.append('\\midrule\nMédia (sem categ.) & ' + ' & '.join(f'{v:.3f}' for v in pc.mean()) + ' \\\\')
            rk = pc.rank(axis=1, ascending=False).mean()
            rows.append('Posto médio (sem categ.) & ' + ' & '.join(f'{rk[m]:.2f}' for m in MAIN) + ' \\\\')
            app.append(longtable(f'{met} por base na condição {COND_SHORT[c]} ({cond_tt(c)}). $^{{c}}$: base com variáveis '
                                 f'categóricas. Negrito: maior valor da linha (três casas). --: métrica indefinida.',
                                 f'tab:app-{met}-{COND_SHORT[c]}', 'Base & ' + ' & '.join(SHORT[m] for m in MAIN), rows,
                                 'l' + 'r' * len(MAIN)))
    grid_app = []
    for c in conds:
        piv = d[d.condition == c].pivot(index='id', columns='method', values='mean_ari')[grid + ['Auto_RMFCM']]
        grid_app.append(longtable(f'Grade fixa de $\\lambda$ e Auto-RMFCM: ARI por base na condição {COND_SHORT[c]} '
                                  f'({cond_tt(c)}). Negrito: maior valor da linha.', f'tab:grid-{COND_SHORT[c]}',
                                  'Base & ' + ' & '.join(f'{l:g}' for l in GRID_REAL) + ' & Auto',
                                  [f'{names[i]}{cat_mark[i]} & ' + bold_row(piv.loc[i]) + ' \\\\' for i in piv.index],
                                  'l' + 'r' * (len(grid) + 1)))
    R['app_values'] = '\n'.join(app)
    R['app_grid'] = '\n'.join(grid_app)
    R['tp_figs'], R['tp_speed'], R['tp_table'] = real_tradeoff(dc, conds, S)
    return R


def real_text(S, conds):
    out = []
    p9 = conds[-1]
    lc = S['lam_cond']
    zeros = ', '.join(f'{COND_SHORT[c]}: {lc[c]["zero"]}' for c in conds if lc[c]['zero'])
    pos = []
    for c in conds:
        r = S['cond'][c]['rank']['ARI']
        order = sorted(r, key=r.get)
        pos.append(f'{COND_SHORT[c]}: {order.index("Auto_RMFCM") + 1} e {order.index("RMFCM") + 1}')
    r9 = S['cond'][p9]['rank']['ARI']
    f9 = S['cond'][p9]['fried']['ARI'][1]
    sig9 = [r for r in S['cond'][p9]['comp'] if r['met'] == 'ARI' and (r['pw_h'] < 0.05 or r['ps_h'] < 0.05)]
    sig9_txt = '; '.join(f'{NAMES[r["prop"]]} {"sobre" if r["delta"] > 0 else "abaixo de"} {NAMES[r["other"]]} '
                         f'({r["w"]}/{r["t"]}/{r["l"]})' for r in sig9) or 'nenhuma'
    order9 = sorted(r9, key=r9.get)
    txt = ('Os resultados variam com a condição de pré-processamento, e por isso cada condição é analisada '
           'separadamente (Tabela~\\ref{tab:real-summary}). Posições do Auto-RMFCM e do RMFCM entre os nove métodos '
           'no posto médio de ARI, por condição: ' + '; '.join(pos) + '. ')
    txt += (f'Na condição sem PCA ({COND_SHORT[p9]}), os postos médios de ARI do RMFCM e do Auto-RMFCM são '
            f'{r9["RMFCM"]:.2f} ({order9.index("RMFCM") + 1}.\\textsuperscript{{o}}) e {r9["Auto_RMFCM"]:.2f} '
            f'({order9.index("Auto_RMFCM") + 1}.\\textsuperscript{{o}}); o teste de Friedman em ARI nessa condição '
            f'{"não " if f9 >= 0.05 else ""}é significativo ($p_{{Holm}}={sci(f9).strip("$")}$), e as diferenças par a '
            f'par significativas em ARI após Holm são: {sig9_txt}. ')
    if f9 >= 0.05:
        txt += ('A vantagem sem PCA é, portanto, de posição média, não de superioridade estatisticamente demonstrada. ')
    out.append(txt)
    beat ='; '.join(f'{COND_SHORT[c]}: {lc[c]["beat"]} (Auto) e {lc[c]["beat_rm"]} (RMFCM) de {lc[c]["n"]}' for c in conds)
    out.append('Número de bases sem variáveis categóricas em que o proposto supera o maior ARI dos sete concorrentes, '
               'por condição: ' + beat + '. Os estudos de caso da Seção~\\ref{sec:cases} comparam a estrutura de '
               f'dispersão das bases de {COND_SHORT[p9]} em que os propostos mais ganham e mais perdem com a dos '
               'cenários sintéticos.')
    out.append('Com a calibração restrita às variáveis de MAD positivo, $\\lambda_A=0$ ocorreu, nas bases sem variáveis '
               'categóricas, apenas onde todas as variáveis têm MAD nulo' + (f' ({zeros})' if zeros else ' (nenhum caso)') +
               '. Com PCA de duas ou cinco componentes (P1--P8), $p$ é pequeno e o limite superior $p^{-m}$ de '
               '$\\lambda_A$ é relativamente grande ($0.25$ para $p=2$ e $0.04$ para $p=5$); em P9, sem PCA, $p$ é o '
               'número original de atributos e o limite é bem menor. Com branqueamento, as componentes contínuas têm '
               'variância unitária e $\\lambda_A$ depende somente dos MADs relativos. Diferenças entre condições não devem '
               'ser atribuídas exclusivamente ao ajuste de $\\lambda$, pois a transformação modifica o próprio critério de '
               'agrupamento. A restrição a MAD positivo foi introduzida depois de observado, nestes mesmos dados, o colapso '
               'da regra anterior; a melhora correspondente em P9 não é, portanto, uma validação independente da regra.')
    return '\n\n'.join(out)



# ---------------------------------------------------------------------------
# Case studies (reference condition P9): data descriptors common to synthetic and real data
# ---------------------------------------------------------------------------

# Clustering metrics common to the synthetic and the real experiments (E_V exists only in the
# synthetic ones): label in the report -> column of the synthetic results.
COMMON_METRICS = {'ARI': 'ARI', 'NMI': 'NMI', 'FR': 'FR', 'FARI': 'FARI', 'FJ': 'FJaccard', 'FS': 'FSilhouette'}
CASE_METRIC = 'ARI'   # metric that chooses the case studies (the others are reported separately)
N_CASES = 2


M_FUZZ = 2.0          # fuzzifier of every method
REF_LAMBDA = 1e-3     # fixed lambda of the RMFCM


def effective_dissimilarity(X, V, lam, m=M_FUZZ):
    """D_lambda(x, v) of Eq. (effective) for every object and prototype (n x c): the multivariate
    term (sum_j d_j^{-1/(m-1)})^{1-m}, zero when a coordinate coincides with the prototype, plus
    lambda times the squared Euclidean distance. The RMFCM assigns x to the prototype of smallest D."""
    out = np.empty((len(X), len(V)))
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        for i, v in enumerate(V):
            d = (X - v) ** 2
            pos = d > 0
            s = np.where(pos, np.where(pos, d, 1.0) ** (-1 / (m - 1)), 0.0).sum(axis=1)
            first = np.where(pos.all(axis=1), s ** (1 - m), 0.0)
            out[:, i] = first + lam * d.sum(axis=1)
    return out


def data_descriptors(X, y, m=M_FUZZ):
    """Statistics of a labeled dataset in the space where it is clustered, computed in the same way
    for the synthetic and the real data, each tied to a piece of the RMFCM / Auto-RMFCM (the labels
    only describe the data; no method uses them). Constant variables are dropped first.
      rho        smallest / largest class size;
      Hw, D, I   within-class dispersion per variable relative to the marginal one: heterogeneity
                 between variables (log10 max/min, mean over classes weighted by size), divergence of
                 the centred log-profiles between classes and fraction of (class pair, variable pair)
                 whose order is reversed (inversion);
      Fmax, peff Fisher ratio of each variable (between-class / within-class variance): the largest
                 one, and the effective number of separating variables (sum F)^2 / sum F^2;
      rw         mean absolute within-class correlation between variables (weighted by class size);
      kurt, skew median over the variables of the excess kurtosis and of the absolute skewness;
      madsd      median of MAD_j / sigma_j (0.674 for a normal variable);
      mad0       fraction of variables with null MAD (left out of the Auto-RMFCM calibration);
      modal      mean over the variables of the proportion of the most frequent value (ties);
      Hvar, Hmad log10(max/min) of the marginal variances and of the positive MADs;
      lamA       lambda of the Auto-RMFCM, Eq. (auto-lambda), from these data;
      kRM, kA    lambda * p^m for the RMFCM (lambda = 0.001) and the Auto-RMFCM: weight of the
                 Euclidean term relative to the upper bound p^{-m} of the multivariate one (Prop. 7-8);
      acc_*      fraction of objects whose own class mean is the nearest prototype, with the class
                 means as prototypes, under each geometry: Euclidean (FCM), D_lambda with lambda = 0
                 (MFCM), 0.001 (RMFCM) and lamA (Auto-RMFCM), diagonal distance per class with unit
                 product of weights (FCM-D) and covariance per class with unit determinant (GK)."""
    X, y = np.asarray(X, float), np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    gv = X.var(axis=0)
    keep = gv > 1e-12
    X, gv = X[:, keep], gv[keep]
    n, p = X.shape
    w = counts / n
    sd = np.sqrt(gv)
    mad = np.median(np.abs(X - np.median(X, axis=0)), axis=0)
    pos = mad > 1e-12
    mu = np.array([X[y == k].mean(axis=0) for k in classes])
    wv = np.array([X[y == k].var(axis=0) for k in classes])

    L = np.log10(np.maximum(wv / gv, 1e-12))
    C = L - L.mean(axis=1, keepdims=True)
    D = float(np.mean(np.sqrt((w[:, None] * (C - (w[:, None] * C).sum(axis=0)) ** 2).sum(axis=0))))
    iu = np.triu_indices(p, 1)
    inv = tot = 0
    for a in range(len(classes)):
        for b in range(a + 1, len(classes)):
            da, db = (L[a][:, None] - L[a][None, :])[iu], (L[b][:, None] - L[b][None, :])[iu]
            inv += int(np.sum(np.sign(da) * np.sign(db) < 0))
            tot += len(da)

    F = (w[:, None] * (mu - X.mean(axis=0)) ** 2).sum(axis=0) / np.maximum((w[:, None] * wv).sum(axis=0), 1e-12)
    rs = []
    for k in classes:
        Z = X[y == k]
        ok = Z.std(axis=0) > 1e-12
        if len(Z) > 2 and ok.sum() > 1:
            R = np.corrcoef(Z[:, ok].T)
            rs.append(np.abs(R[np.triu_indices(ok.sum(), 1)]).mean())
        else:
            rs.append(0.0)

    lamA = float(np.min(sd[pos] * mad[pos]) / (p ** m * np.max(sd[pos] * mad[pos]))) if pos.any() else 0.0
    acc = lambda dist: float(np.mean(classes[dist.argmin(axis=1)] == y))
    floor = 1e-9 * gv.mean()
    gm = np.exp(np.mean(np.log(np.maximum(wv, floor)), axis=1))
    diag = np.stack([((X - mu[i]) ** 2 / np.maximum(wv[i], floor)).sum(axis=1) * gm[i] for i in range(len(classes))], 1)
    cov = []
    for i, k in enumerate(classes):
        Z = X[y == k]
        S_ = np.cov(Z.T, bias=True).reshape(p, p) + floor * np.eye(p)
        _, logdet = np.linalg.slogdet(S_)
        Q = np.linalg.solve(S_, (X - mu[i]).T).T
        cov.append(np.exp(logdet / p) * np.einsum('kj,kj->k', X - mu[i], Q))
    return {
        'n': n, 'p': p, 'c': len(classes), 'nmin': int(counts.min()), 'rho': counts.min() / counts.max(),
        'Hw': float(np.sum(w * (L.max(axis=1) - L.min(axis=1)))), 'D': D, 'I': inv / tot if tot else np.nan,
        'Fmax': float(F.max()), 'peff': float(F.sum() ** 2 / np.sum(F ** 2)),
        'rw': float(np.sum(w * np.array(rs))),
        'kurt': float(np.median(stats.kurtosis(X, axis=0))), 'skew': float(np.median(np.abs(stats.skew(X, axis=0)))),
        'madsd': float(np.median(mad / sd)), 'mad0': float(np.mean(~pos)),
        'modal': float(np.mean([np.unique(X[:, j], return_counts=True)[1].max() / n for j in range(p)])),
        'Hvar': float(np.log10(gv.max() / gv.min())),
        'Hmad': float(np.log10(mad[pos].max() / mad[pos].min())) if pos.any() else np.nan,
        'lamA': lamA, 'kRM': REF_LAMBDA * p ** m, 'kA': lamA * p ** m,
        'acc_FCM': acc(((X[:, None, :] - mu[None]) ** 2).sum(axis=2)),
        'acc_MFCM': acc(effective_dissimilarity(X, mu, 0.0, m)),
        'acc_RMFCM': acc(effective_dissimilarity(X, mu, REF_LAMBDA, m)),
        'acc_Auto': acc(effective_dissimilarity(X, mu, lamA, m)),
        'acc_Diag': acc(diag), 'acc_Cov': acc(np.stack(cov, axis=1)),
    }


# Statistics of the case studies, grouped by the piece of the method they probe:
# (block, [(key, label, format)])
STAT_BLOCKS = [
    ('Classes', [('rho', '$\\rho$', '{:.2f}')]),
    ('Dispersão por grupo e variável', [('Hw', '$H_w$', '{:.2f}'), ('D', '$D$', '{:.3f}'), ('I', '$I$', '{:.3f}')]),
    ('Separação por variável', [('Fmax', '$F_{\\max}$', '{:.2f}'), ('peff', '$p_{ef}$', '{:.1f}')]),
    ('Dependência entre variáveis', [('rw', '$\\bar r_w$', '{:.2f}')]),
    ('Forma das marginais e empates', [('kurt', 'curtose', '{:.2f}'), ('skew', '$|$assimetria$|$', '{:.2f}'),
                                       ('madsd', 'MAD$/\\sigma$', '{:.2f}'), ('mad0', 'fração MAD $=0$', '{:.2f}'),
                                       ('modal', 'proporção modal', '{:.3f}')]),
    ('Escala e regularização', [('p', '$p$', '{:.0f}'), ('Hvar', '$H_{var}$', '{:.2f}'), ('Hmad', '$H_{MAD}$', '{:.2f}'),
                                ('lamA', '$\\lambda_A$', '{:.1e}'), ('kRM', '$\\kappa_{RM}$', '{:.3f}'),
                                ('kA', '$\\kappa_A$', '{:.3f}')]),
    ('Decisão com os protótipos verdadeiros', [('acc_FCM', 'euclidiana (FCM)', '{:.3f}'),
                                               ('acc_MFCM', '$D_\\lambda$, $\\lambda=0$ (MFCM)', '{:.3f}'),
                                               ('acc_RMFCM', '$D_\\lambda$, $\\lambda=0.001$ (RMFCM)', '{:.3f}'),
                                               ('acc_Auto', '$D_\\lambda$, $\\lambda=\\lambda_A$ (Auto)', '{:.3f}'),
                                               ('acc_Diag', 'diagonal por grupo (FCM-D)', '{:.3f}'),
                                               ('acc_Cov', 'covariância por grupo (GK)', '{:.3f}')]),
]
STAT_LABEL = {k: lab for _, rows in STAT_BLOCKS for k, lab, _ in rows}
STAT_FMT = {k: f for _, rows in STAT_BLOCKS for k, _, f in rows}

# The bridge: each conclusion of the synthetic study, the piece of the method behind it and the
# statistics that probe it in the data.
BRIDGE = [
    ('Os propostos ganham quando os grupos têm perfis de dispersão próprios, com inversão da ordem das '
     'variâncias entre os grupos (S1, S2), e perdem sem ela (S3, S4).',
     'Pertinência por grupo e variável: para protótipos fixos, $u_{ijk}/u_{irk}=(d_{irk}/d_{ijk})^{1/(m-1)}$ '
     '(Eq.~\\ref{eq:rmfcm-razao}); cada grupo concentra sua massa nas variáveis em que seus objetos ficam próximos '
     'do protótipo.', ['Hw', 'D', 'I']),
    ('O desbalanceamento isolado não basta (S4 é desbalanceado e os propostos perdem).',
     'A regularização atua sobre a massa total $(\\sum_j u_{ijk})^m$ de cada grupo, sem termo de tamanho de grupo.',
     ['rho']),
    ('A variável de menor dispersão decide a separação; a componente euclidiana isolada divide o grupo alongado.',
     'Com $m=2$, o termo multivariado de $D_\\lambda$ (Eq.~\\ref{eq:effective}) é $(\\sum_j d_{ijk}^{-1})^{-1}$, '
     'uma média harmônica dominada pela coordenada mais próxima do protótipo.',
     ['Fmax', 'peff', 'acc_MFCM', 'acc_FCM']),
    ('Nos controles, métricas globais ou por grupo (FCM-S, FCM-D) bastam.',
     '$d_{ijk}=(x_{kj}-v_{ij})^2$ (Eq.~\\ref{eq:rmfcm-distancia}) é coordenada a coordenada: não há pesos '
     'aprendidos nem covariância, que o GK modela.', ['rw', 'acc_Diag', 'acc_Cov']),
    ('A regularização não é monotônica; seus extremos recuperam o MFCM ($\\lambda=0$) e o FCM '
     '($\\lambda\\to\\infty$).',
     'O componente multivariado não excede $p^{-m}\\lVert\\mathbf{x}-\\mathbf{v}\\rVert^2$ '
     '(Eqs.~\\ref{eq:scale-bound} e \\ref{eq:metric-bound}); $\\kappa=\\lambda p^m$ mede o peso do termo '
     'euclidiano, e $\\kappa\\gg1$ aproxima o RMFCM do FCM (Proposição 5).',
     ['p', 'kRM', 'acc_RMFCM']),
    ('A regularização é necessária: sem ela, a coincidência em uma coordenada degenera o MFCM.',
     'Para $\\lambda>0$, $D_\\lambda=0$ só se $\\mathbf{x}=\\mathbf{v}$ (Proposição 8); empates e caudas pesadas '
     'produzem $d_{ijk}\\approx0$ em alguma coordenada, e o termo harmônico se anula.',
     ['kurt', 'skew', 'madsd', 'mad0', 'modal']),
    ('O Auto-RMFCM se aproxima do RMFCM fixo onde há heterogeneidade marginal; o método é sensível a unidades '
     'e à dimensão.',
     '$\\lambda_A=\\rho_{\\min}/(p^m\\rho_{\\max})$ com $\\sigma_j MAD_j$ (Eq.~\\ref{eq:auto-lambda}); '
     '$\\kappa_A=\\rho_{\\min}/\\rho_{\\max}\\le1$.', ['Hvar', 'Hmad', 'lamA', 'kA', 'acc_Auto']),
]


def synthetic_descriptors(B=100):
    from datasets_synthetic import selectDataset
    out = {}
    for sid, s in SCENARIOS.items():
        np.random.seed(42)
        out[s] = pd.DataFrame([data_descriptors(*selectDataset(sid)[:2]) for _ in range(B)]).mean().to_dict()
    return out


def case_study(rdf, conds, S):
    """Case studies in the reference condition P9 (z-score, no PCA): the N_CASES datasets without
    categorical variables where the best of the two proposals most exceeds the best of the seven
    competitors in CASE_METRIC, and the N_CASES where it falls most below. Every other common
    metric is reported on its own (metrics are never combined, datasets never pooled). The data
    statistics of the cases are set against those of the synthetic scenarios, each tied to a
    piece of the mathematics of the proposals (BRIDGE)."""
    p9 = conds[-1]
    P = COND_SHORT[p9]
    prep = dict(study_conditions())[p9]
    names = S['names']
    import datasets_real
    d = rdf[(rdf.condition == p9) & rdf.id.isin(S['cont_ids']) & rdf.method.isin(MAIN)]
    rows = []
    for i in S['cont_ids']:
        g = d[d.id == i].set_index('method')
        r = {'id': i}
        for lab, col in REAL_METRICS:
            r[lab] = g.loc[PROPOSED, col].max() - g.loc[COMPETITORS, col].max()
            r['best_' + lab] = g.loc[COMPETITORS, col].idxmax()
        rows.append(r)
    t = pd.DataFrame(rows).set_index('id')
    order = t[CASE_METRIC].dropna().sort_values(ascending=False).index
    wins, losses = list(order[:N_CASES]), list(order[::-1][:N_CASES])
    for i in wins + losses:
        with contextlib.redirect_stdout(io.StringIO()):
            X, ref, _, _ = datasets_real.selectDataset(i, prep)
        for k, v in data_descriptors(X, ref).items():
            t.loc[i, k] = v

    syn = synthetic_descriptors()
    mean = S['mean']
    syn_delta = {s: {lab: max(mean[(m, s, col)] for m in PROPOSED) - max(mean[(m, s, col)] for m in COMPETITORS)
                     for lab, col in COMMON_METRICS.items()} for s in SCENARIOS.values()}
    syn_best = {s: max(COMPETITORS, key=lambda m: mean[(m, s, COMMON_METRICS[CASE_METRIC])]) for s in SCENARIOS.values()}
    syn_win = [s for s in SCENARIOS.values() if syn_delta[s][CASE_METRIC] > 0]
    syn_lose = [s for s in SCENARIOS.values() if s not in syn_win]

    fmt = lambda v: '--' if not np.isfinite(v) else f'{v:+.3f}'
    perf = [f'Sintético & {s} & ' + ' & '.join(fmt(syn_delta[s][m]) for m in COMMON_METRICS) +
            f' & {NAMES[syn_best[s]]} \\\\' for s in SCENARIOS.values()]
    perf.append('\\midrule')
    for kind, ids in [('Real: ganha', wins), ('Real: perde', losses)]:
        perf += [f'{kind} & {names[i]} & ' + ' & '.join(fmt(t.loc[i, m]) for m in COMMON_METRICS) +
                 f' & {NAMES[t.loc[i, "best_" + CASE_METRIC]]} \\\\' for i in ids]
    tab_perf = table(
        f'Estudos de caso: $\\Delta$ = melhor dos dois propostos (RMFCM, Auto-RMFCM) menos o melhor dos sete '
        f'concorrentes, em cada métrica comum aos experimentos sintéticos e reais, separadamente (positivo: o proposto '
        f'supera todos os concorrentes na métrica). Sintéticos: média de cada métrica nas {S["reps"]} réplicas do '
        f'cenário; reais: condição {P} ({cond_tt(p9)}). As bases reais são as {N_CASES} de maior e as {N_CASES} de '
        f'menor $\\Delta$ em {CASE_METRIC} entre as {len(t)} bases sem variáveis categóricas; as demais colunas não '
        f'entram na escolha. Última coluna: concorrente de maior {CASE_METRIC}.', 'tab:case-perf',
        'Origem & Caso & ' + ' & '.join(COMMON_METRICS) + f' & Melhor conc. ({CASE_METRIC})', perf,
        'll' + 'r' * len(COMMON_METRICS) + 'l')

    ext, S_ext = [], {}
    cases = set(wins + losses)
    mark = lambda i, v: (f'\\textbf{{{names[i]}}}' if i in cases else names[i]) + f' ({v:+.3f})'
    for lab, _ in REAL_METRICS:
        o = t[lab].dropna().sort_values(ascending=False)
        top, bot = list(o.index[:N_CASES]), list(o.index[::-1][:N_CASES])
        S_ext[lab] = (top, bot)
        ext.append(f'{lab} & ' + '; '.join(mark(i, o[i]) for i in top) + ' & ' + '; '.join(mark(i, o[i]) for i in bot) + ' \\\\')
    tab_ext = table(
        f'Condição {P}, cada métrica separadamente: as {N_CASES} bases de maior e as {N_CASES} de menor $\\Delta$ '
        f'(melhor proposto menos melhor concorrente). Em negrito, as bases dos estudos de caso, escolhidas por '
        f'{CASE_METRIC}.', 'tab:case-ext', 'Métrica & Maiores $\\Delta$ & Menores $\\Delta$', ext,
        'lp{6.4cm}p{6.4cm}', '\\scriptsize')

    # Mechanism map: synthetic conclusion -> mathematics of the proposals -> statistics
    tab_map = ('\\begin{table}[htbp]\n\\centering\n\\scriptsize\n\\caption{Ponte entre os sintéticos e os dados reais: '
               'cada conclusão dos cenários sintéticos, a parte da formulação do RMFCM ou do Auto-RMFCM que a explica e '
               'as estatísticas dos dados que a verificam (valores na Tabela~\\ref{tab:case-stats}).}\n'
               '\\label{tab:case-map}\n\\begin{tabular}{p{.45cm}p{4.3cm}p{6.3cm}p{2.9cm}}\n\\toprule\n'
               '& Conclusão dos sintéticos & Mecanismo nos propostos & Estatísticas \\\\\n\\midrule\n' +
               '\n'.join(f'C{q + 1} & {concl} & {mech} & {", ".join(STAT_LABEL[k] for k in keys)} \\\\'
                         for q, (concl, mech, keys) in enumerate(BRIDGE)) +
               '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')

    # Statistics of the 8 cases, one row per statistic (no pooling over datasets)
    tag = lambda pos_: '$^{+}$' if pos_ else '$^{-}$'
    head = ('Estatística & ' + ' & '.join(f'{s}{tag(s in syn_win)}' for s in SCENARIOS.values()) + ' & ' +
            ' & '.join(f'{names[i]}{tag(i in wins)}' for i in wins + losses))
    srows = []
    for q, (block, items) in enumerate(STAT_BLOCKS):
        if q:
            srows.append('\\midrule')
        srows.append(f'\\multicolumn{{{1 + len(SCENARIOS) + len(cases)}}}{{l}}{{\\emph{{{block}}}}} \\\\')
        for k, lab_, f in items:
            vals = [syn[s][k] for s in SCENARIOS.values()] + [t.loc[i, k] for i in wins + losses]
            srows.append(f'{lab_} & ' + ' & '.join('--' if not np.isfinite(v) else f.format(v) for v in vals) + ' \\\\')
    tab_stats = table(
        f'Estatísticas dos dados, calculadas da mesma forma nos sintéticos (média de cada estatística em 100 amostras '
        f'do cenário, semente 42, escala original) e em cada base real (espaço de agrupamento da condição {P}); '
        f'$^{{+}}$/$^{{-}}$: o melhor proposto ganha/perde em {CASE_METRIC}. $\\rho$: menor sobre maior classe; '
        f'$H_w$, $D$, $I$: heterogeneidade entre variáveis, divergência entre classes e inversão das variâncias '
        f'intraclasse relativas às marginais; $F_{{\\max}}$ e $p_{{ef}}=(\\sum_j F_j)^2/\\sum_j F_j^2$: maior razão '
        f'de Fisher por variável e número efetivo de variáveis que separam as classes; $\\bar r_w$: correlação absoluta '
        f'média intraclasse; curtose (excesso), $|$assimetria$|$ e MAD$/\\sigma$: medianas nas variáveis (normal: 0, 0 '
        f'e 0.67); fração MAD $=0$ e proporção modal: empates; $H_{{var}}$, $H_{{MAD}}$: $\\log_{{10}}$ de máximo sobre '
        f'mínimo das variâncias e MADs marginais; $\\lambda_A$ por~\\eqref{{eq:auto-lambda}}; $\\kappa=\\lambda p^m$ '
        f'($m=2$) para $\\lambda=0.001$ e $\\lambda_A$. Últimas linhas: fração de objetos cujo centro da própria classe '
        f'é o protótipo mais próximo, usando os centros das classes como protótipos, em cada geometria. Os rótulos '
        f'só descrevem os dados.', 'tab:case-stats', head, srows,
        'l' + 'r' * (len(SCENARIOS) + len(cases)), '\\scriptsize')

    S['case'] = {'t': t, 'wins': wins, 'losses': losses, 'syn': syn, 'syn_delta': syn_delta,
                 'syn_win': syn_win, 'syn_lose': syn_lose, 'P': P, 'ext': S_ext}
    return tab_perf + tab_ext + tab_map + tab_stats, case_text(S)


def case_text(S):
    cs = S['case']
    t, syn, P, sd = cs['t'], cs['syn'], cs['P'], cs['syn_delta']
    names = S['names']
    sw, sl = cs['syn_win'], cs['syn_lose']
    wins, losses = cs['wins'], cs['losses']
    allc = wins + losses
    scen = list(SCENARIOS.values())
    mets = list(COMMON_METRICS)
    v = lambda k, x: STAT_FMT[k].format(x)
    sv = lambda k, ss, lab_=True: ((STAT_LABEL[k] + ' = ') if lab_ else '') + ', '.join(f'{v(k, syn[s][k])} ({s})' for s in ss)
    rv = lambda k, ids, lab_=True: ((STAT_LABEL[k] + ' = ') if lab_ else '') + ', '.join(f'{v(k, t.loc[i, k])} ({names[i]})' for i in ids)
    lo = lambda k: min(syn[s][k] for s in scen)
    hi = lambda k: max(syn[s][k] for s in scen)
    out_rng = lambda k, x: x < lo(k) - 1e-12 or x > hi(k) + 1e-12

    def names_of(ids):
        ids = list(ids)
        if len(ids) == len(allc) and len(ids) > 2:
            return 'todas as quatro bases' if len(ids) == 4 else f'todas as {len(ids)} bases'
        nm = [names[i] for i in ids]
        return nm[0] if len(nm) == 1 else ', '.join(nm[:-1]) + ' e ' + nm[-1]
    pos = lambda vals: [m for m in mets if np.isfinite(vals[m]) and vals[m] > 0]
    neg = lambda vals: [m for m in mets if np.isfinite(vals[m]) and vals[m] < 0]

    def signs(vals):
        p_, n_ = pos(vals), neg(vals)
        if not p_:
            return 'negativo em todas as métricas'
        if not n_:
            return 'positivo em todas as métricas'
        return f'positivo em {", ".join(p_)} e negativo em {", ".join(n_)}'

    out = [
        f'Nos sintéticos, $\\Delta$ por métrica (Tabela~\\ref{{tab:case-perf}}) é ' +
        '; '.join(f'{s}: {signs(sd[s])}' for s in scen) +
        f'. Pela métrica de referência, {CASE_METRIC}, os propostos ganham em {", ".join(sw)} e perdem em '
        f'{", ".join(sl)}. As bases reais são lidas uma a uma e cada métrica separadamente; a '
        f'Tabela~\\ref{{tab:case-ext}} mostra, métrica a métrica, quais bases têm os maiores e os menores $\\Delta$. '
        f'A Tabela~\\ref{{tab:case-map}} organiza a ponte: cada conclusão dos sintéticos (C1--C{len(BRIDGE)}) é '
        f'associada à parte da formulação que a produz e às estatísticas dos dados que a verificam; a '
        f'Tabela~\\ref{{tab:case-stats}} traz os valores nos quatro cenários e nas quatro bases.']

    # C1: group-specific dispersion profiles and inversion
    I_cut = (min(syn[s]['I'] for s in sw) + max(syn[s]['I'] for s in sl)) / 2
    D_cut = (min(syn[s]['D'] for s in sw) + max(syn[s]['D'] for s in sl)) / 2
    inv_cases = [i for i in allc if t.loc[i, 'I'] > I_cut and t.loc[i, 'D'] > D_cut]
    c1 = (f'\\paragraph{{C1: perfis de dispersão por grupo.}} Nos sintéticos, $I$ e $D$ separam os cenários '
          f'favoráveis ({sv("I", sw)}; {sv("D", sw)}) dos controles ({sv("I", sl)}; {sv("D", sl)}), enquanto $H_w$ não '
          f'os separa ({sv("Hw", scen)}). É o que prevê a Eq.~\\eqref{{eq:rmfcm-razao}}: a pertinência por grupo e '
          f'variável só traz informação que uma métrica única não traz quando cada grupo tem as suas variáveis de baixa '
          f'dispersão. Com os limiares no ponto médio entre os dois conjuntos ($I>{I_cut:.3f}$ e $D>{D_cut:.3f}$), ')
    if inv_cases:
        w_in = [i for i in inv_cases if i in wins]
        l_in = [i for i in inv_cases if i in losses]
        c1 += (f'têm perfis próprios com inversão {names_of(inv_cases)}' +
               (f'; {names_of(w_in)} {"ganha" if len(w_in) == 1 else "ganham"}' if w_in else '') +
               (f' e {names_of(l_in)} {"perde" if len(l_in) == 1 else "perdem"}' if l_in else '') + '. ')
        c1 += ('A inversão acompanha os ganhos, como nos sintéticos, mas nos reais não é suficiente para eles. '
               if w_in and l_in else
               'A inversão acompanha os ganhos e falta nas perdas, como nos sintéticos. ' if w_in else
               'A inversão não acompanha os ganhos nos reais. ')
    else:
        c1 += 'nenhuma das quatro bases tem o perfil dos cenários favoráveis. '
    c1 += f'Valores nos reais: {rv("I", allc)}; {rv("D", allc)}.'
    out.append(c1)

    # C2: imbalance
    minority_l = [s for s in sl if syn[s]['rho'] < 0.5]
    out.append(
        f'\\paragraph{{C2: desbalanceamento.}} Nos sintéticos, {sv("rho", scen)}: '
        + (f'{", ".join(minority_l)} tem classe minoritária e os propostos perdem, ' if minority_l else '')
        + 'de modo que o tamanho das classes não decide; a regularização atua sobre a massa total de cada grupo, '
          f'sem termo de tamanho. Nos reais, {rv("rho", allc)}; '
        + ('as bases em que os propostos ganham têm classes menos desbalanceadas do que as bases em que perdem, o que '
           'confirma que o desbalanceamento não explica o ganho.'
           if min(t.loc[i, 'rho'] for i in wins) > max(t.loc[i, 'rho'] for i in losses) else
           'o desbalanceamento não ordena ganhos e perdas, coerente com os sintéticos.'))

    # C3: separation concentrated in one variable (harmonic term)
    out_sep = [i for i in allc if out_rng('Fmax', t.loc[i, 'Fmax']) and out_rng('peff', t.loc[i, 'peff'])]
    c3 = (f'\\paragraph{{C3: separação concentrada em uma variável.}} Com $m=2$, o termo multivariado de $D_\\lambda$ '
          f'(Eq.~\\eqref{{eq:effective}}) é uma média harmônica das distâncias por coordenada e decide pela coordenada '
          f'mais próxima do protótipo. Nos sintéticos, a separação está em uma variável: $F_{{\\max}}$ de '
          f'{v("Fmax", lo("Fmax"))} a {v("Fmax", hi("Fmax"))} e $p_{{ef}}$ de {v("peff", lo("peff"))} a '
          f'{v("peff", hi("peff"))}; com os centros verdadeiros, a regra do MFCM ($\\lambda=0$) acerta de '
          f'{v("acc_MFCM", lo("acc_MFCM"))} a {v("acc_MFCM", hi("acc_MFCM"))}, contra {sv("acc_FCM", scen, False)} da regra '
          f'euclidiana. Nos reais, {rv("Fmax", allc)} e {rv("peff", allc)}')
    c3 += (f': em {names_of(out_sep)}, a separação está diluída em muitas variáveis fracas, fora da faixa dos '
           f'sintéticos' if out_sep else '') + '. '
    worse = [i for i in allc if t.loc[i, 'acc_MFCM'] < t.loc[i, 'acc_FCM']]
    c3 += (f'A regra do MFCM acerta {rv("acc_MFCM", allc, False)}, ' +
           (f'abaixo da euclidiana em {names_of(worse)} ({rv("acc_FCM", worse, False)}). ' if worse else 'sem perda para a euclidiana. ') +
           'Nesse regime, nenhuma coordenada isolada separa as classes, e o termo harmônico perde a vantagem que tem nos '
           'sintéticos: é um regime que os cenários não cobrem e que vale para ganhos e perdas.')
    out.append(c3)

    # C5 before C4 in the text? keep the order of the table
    # C4: coordinate-wise dissimilarity, no covariance
    cov_better = [i for i in allc if t.loc[i, 'acc_Cov'] > t.loc[i, 'acc_RMFCM']]
    gk_best = [i for i in losses if t.loc[i, 'best_' + CASE_METRIC] == 'GK']
    out.append(
        f'\\paragraph{{C4: dissimilaridade por coordenada, sem covariância.}} As populações sintéticas têm covariâncias '
        f'diagonais, e {sv("rw", scen)} é só flutuação amostral; nos controles, a geometria diagonal por '
        f'grupo acerta {sv("acc_Diag", sl, False)}, contra {sv("acc_RMFCM", sl, False)} da regra do RMFCM, o que explica a vantagem '
        f'de FCM-S e FCM-D. Nos reais, {rv("rw", allc)}: há correlação intraclasse, que $d_{{ijk}}$ ignora. ' +
        (f'A geometria de covariância por grupo supera a do RMFCM em {names_of(cov_better)} '
         f'({rv("acc_Cov", cov_better, False)}, contra {rv("acc_RMFCM", cov_better, False)}); como a covariância é '
         f'estimada na própria amostra, com poucos objetos por variável na menor classe ('
         + ', '.join(f'{t.loc[i, "nmin"] / t.loc[i, "p"]:.1f} ({names[i]})' for i in cov_better) +
         '), esse acerto é otimista e indica a presença de estrutura de correlação, não um desempenho atingível. '
         if cov_better else '') +
        (f'Nas perdas, o melhor concorrente em {CASE_METRIC} é o GK em {names_of(gk_best)}, o único concorrente que '
         f'modela covariância. ' if gk_best else '') +
        ('A correlação também existe nas bases em que os propostos ganham, de modo que ela limita os propostos sem '
         'decidir sozinha o resultado.' if any(t.loc[i, 'rw'] >= min(t.loc[j, 'rw'] for j in losses) for i in wins)
         else 'As bases em que os propostos ganham têm menos correlação do que as em que perdem.'))

    # C5: scale of the regularization
    k_low = [i for i in allc if t.loc[i, 'kRM'] < 1]
    k_high = [i for i in allc if t.loc[i, 'kRM'] >= 1]
    gain = [i for i in allc if t.loc[i, 'acc_RMFCM'] > t.loc[i, 'acc_MFCM']]
    out.append(
        f'\\paragraph{{C5: escala da regularização.}} Pelas Eqs.~\\eqref{{eq:scale-bound}} e '
        f'\\eqref{{eq:metric-bound}}, o termo multivariado não excede $p^{{-m}}\\lVert\\mathbf{{x}}-\\mathbf{{v}}\\rVert^2$, '
        f'e $\\kappa=\\lambda p^m$ mede o peso do termo euclidiano. Nos sintéticos ($p=2$), $\\kappa_{{RM}}$ = '
        f'{v("kRM", syn[scen[0]]["kRM"])}: o RMFCM opera como um MFCM sem degenerescência, e a regra de decisão com '
        f'$\\lambda=0.001$ acerta quase o mesmo que a do MFCM ({sv("acc_RMFCM", scen, False)}). Nos reais, {rv("p", allc)} e '
        f'{rv("kRM", allc)}' +
        (f'; em {names_of(k_high)}, $\\kappa_{{RM}}\\ge1$ e, pela Proposição 5, o RMFCM se aproxima do FCM' if k_high else '') +
        (f'; em {names_of(k_low)}, o termo multivariado ainda pesa' if k_low else '') +
        f'. A regularização eleva o acerto da regra de decisão em relação ao MFCM em {names_of(gain) or "nenhuma base"} '
        f'({rv("acc_RMFCM", gain, False)}). Nos reais, portanto, o ganho do RMFCM sobre o MFCM vem da componente euclidiana, '
        f'ao passo que, nos sintéticos, vem da componente multivariada.')

    # C6: ties and heavy tails
    shape = ['kurt', 'skew', 'madsd', 'mad0', 'modal']
    far = {i: [STAT_LABEL[k] for k in shape if out_rng(k, t.loc[i, k])] for i in allc}

    def dist(k, x):
        if not out_rng(k, x):
            return 0.0
        span = max(hi(k) - lo(k), 1e-12)
        return (lo(k) - x if x < lo(k) else x - hi(k)) / span

    sep_stats = [k for k in shape if min(dist(k, t.loc[i, k]) for i in losses) > max(dist(k, t.loc[i, k]) for i in wins)]
    out.append(
        f'\\paragraph{{C6: empates e caudas.}} A regularização foi introduzida para impedir que a coincidência em uma '
        f'coordenada anule a dissimilaridade (Proposição 8). Nos sintéticos não há empates (fração MAD $=0$ de '
        f'{v("mad0", hi("mad0"))}) e a forma das marginais vem só da mistura (curtose de {v("kurt", lo("kurt"))} a '
        f'{v("kurt", hi("kurt"))}, MAD$/\\sigma$ de {v("madsd", lo("madsd"))} a {v("madsd", hi("madsd"))}). Fora da '
        f'faixa dos sintéticos, por base: ' +
        '; '.join(f'{names[i]}: {", ".join(far[i]) if far[i] else "nenhuma"}' for i in allc) + '. ' +
        (f'As bases em que os propostos perdem se afastam mais da faixa dos sintéticos do que as em que ganham em '
         f'{", ".join(STAT_LABEL[k] for k in sep_stats)} ('
         + '; '.join(rv(k, allc) for k in sep_stats) + '): caudas pesadas e empates concentram os objetos em poucos '
         'valores, produzem $d_{ijk}\\approx0$ e anulam o termo harmônico, que é justamente onde a regra do MFCM tem o '
         f'menor acerto ({rv("acc_MFCM", losses, False)}).' if sep_stats else
         'A forma das marginais não separa as bases em que os propostos ganham das em que perdem.'))

    # C7: Auto-RMFCM calibration
    out.append(
        f'\\paragraph{{C7: calibração do Auto-RMFCM.}} Nos sintéticos, a heterogeneidade marginal é grande '
        f'({sv("Hmad", scen)}) e $\\lambda_A$ fica entre {v("lamA", lo("lamA"))} e '
        f'{v("lamA", hi("lamA"))}. Em {P}, a padronização remove a heterogeneidade das variâncias ({rv("Hvar", allc)}; valores positivos vêm de variáveis binárias, que não são padronizadas), e $\\lambda_A$ passa a '
        f'depender dos MADs relativos e de $p^{{-m}}$: {rv("lamA", allc)}, com {rv("kA", allc)}. A regra do '
        f'Auto-RMFCM acerta {rv("acc_Auto", allc, False)}, contra {rv("acc_RMFCM", allc, False)} da regra com $\\lambda=0.001$.')

    # Per case: where it sits relative to the synthetic range
    keys = [k for _, items in STAT_BLOCKS for k, _, _ in items if not k.startswith('acc_')]
    within = {i: [STAT_LABEL[k] for k in keys if np.isfinite(t.loc[i, k]) and not out_rng(k, t.loc[i, k])] for i in allc}
    outside = {i: [STAT_LABEL[k] for k in keys if np.isfinite(t.loc[i, k]) and out_rng(k, t.loc[i, k])] for i in allc}
    common_out = [lab for lab in outside[allc[0]] if all(lab in outside[i] for i in allc)]
    ok = {'C1': bool(inv_cases) and any(i in wins for i in inv_cases),
          'C2': min(t.loc[i, 'rho'] for i in wins) > max(t.loc[i, 'rho'] for i in losses),
          'C6': bool(sep_stats)}
    txt_ok = {'C1': 'o ganho aparece com perfis de dispersão próprios por grupo, como em S1 e S2',
              'C2': 'o desbalanceamento não explica o ganho, como em S4',
              'C6': 'as perdas concentram-se onde caudas pesadas e empates degeneram o termo multivariado'}
    out.append(
        '\\paragraph{Síntese.} ' +
        ' '.join(f'{names[i]} ({"ganha" if i in wins else "perde"} em {CASE_METRIC}, $\\Delta={t.loc[i, CASE_METRIC]:+.3f}$) '
                 f'fica dentro da faixa dos sintéticos em {", ".join(within[i]) or "nenhuma estatística"} e fora dela em '
                 f'{", ".join(outside[i]) or "nenhuma"}.' for i in allc) +
        (f' As quatro bases ficam fora da faixa dos sintéticos em {", ".join(common_out)}: essas características '
         f'delimitam o alcance das conclusões sintéticas, que se referem a $p=2$, uma variável separadora, '
         f'covariâncias diagonais e $\\kappa_{{RM}}\\ll1$.' if common_out else '') +
        (' A ponte se sustenta em ' + ' e '.join(k for k, f in ok.items() if f) + ': ' +
         '; '.join(txt_ok[k] for k, f in ok.items() if f) + '.' if any(ok.values()) else
         ' Nenhuma das conclusões C1, C2 e C6 se reproduz com clareza nas quatro bases.') +
        (' C3 a C5 mostram por que o ganho real é menor do que nos sintéticos: com muitas variáveis que separam pouco '
         'cada uma e correlação intraclasse, a decisão do RMFCM passa a depender da componente euclidiana.'
         if out_sep and k_high else '') +
        ' Por usarem os rótulos, essas estatísticas descrevem os dados e não orientam a escolha do método em '
        'um problema novo; quatro bases não permitem generalização.')
    return '\n\n'.join(out)


# ---------------------------------------------------------------------------
# Partition and cluster interpretation (Section sec:interpretacao) in the reference condition P9
# ---------------------------------------------------------------------------

INTERP_DIR = REAL_DIR / 'interpretation'   # written by interpretation_real.py
# Dataset of the interpretation example, chosen after the screening of R in P9 (Table tab:interp-R):
# both proposals have high R, the partition agrees with the classes (the cluster profiles can be
# checked against them) and p, c are close to the example of Pimentel & de Souza (2016). interp_text
# lists the datasets with higher R and why they were not taken.
INTERP_ID = 8
# Variables (order of datasets_real, i.e. the UCI order, after removing constant columns) and classes
# (codes of the reference partition) of the datasets that can be used as the example.
INTERP_INFO = {
    8: {'vars': ['Álcool', 'Ácido málico', 'Cinzas', 'Alcalinidade das cinzas', 'Magnésio', 'Fenóis totais',
                 'Flavonoides', 'Fenóis não flavonoides', 'Proantocianidinas', 'Intensidade de cor', 'Matiz',
                 'OD280/OD315', 'Prolina'],
        # Classes 1, 2, 3 of the data are Barolo (59), Grignolino (71) and Barbera (48): Table 1 of Forina et al.
        # (1986, Vitis 25, 189-201), the source of the data (same order and sizes).
        'classes': {'0': 'Barolo', '1': 'Grignolino', '2': 'Barbera'},
        'about': 'A base Wine reúne {n} vinhos do Piemonte (Itália), das safras de 1970 a 1979, analisados '
                 'por Forina et al.~\\cite{{forina1986}}: {sizes}, as classes 1, 2 e 3 da base (Tabela 1 daquele '
                 'artigo). Cada '
                 'vinho provém de uma única cultivar, e o Barolo é elaborado com a Nebbiolo~\\cite{{cravero2023}}; as '
                 'áreas de produção das três classes se sobrepõem em parte. As {p} variáveis são um subconjunto das 28 '
                 'variáveis químicas e físico-químicas do estudo original.'},
}
INTERP_PROFILE = 0.5   # |prototype| (in standard deviations) from which a variable enters a cluster profile

# Wine (INTERP_ID == 8): univariate Fisher weights (between/within class variance) of Forina et al. (1986),
# Table 2, for the variables of this dataset that the text uses: (all classes, Barolo-Grignolino,
# Barolo-Barbera, Grignolino-Barbera). FORINA_HIGH: the variables of this dataset among the 9 that the authors
# found of high univariate discriminant ability (p. 192; the other two, sulphate and OD280/OD315 of the
# flavanoids, are not in the UCI data), in decreasing order of the total weight.
FORINA_FISHER = {'Flavonoides': (8.13, 1.3, 20.2, 2.9), 'OD280/OD315': (5.07, 0.4, 11.0, 3.8),
                 'Prolina': (3.03, 4.9, 3.9, 0.3), 'Matiz': (2.70, 0.0, 5.5, 2.6),
                 'Fenóis totais': (2.44, 0.8, 5.7, 0.8), 'Álcool': (2.14, 4.3, 0.7, 1.4),
                 'Intensidade de cor': (2.04, 2.5, 0.5, 3.1), 'Alcalinidade das cinzas': (0.79, 0.6, 1.7, 0.1),
                 'Ácido málico': (0.66, 0.0, 1.1, 0.9)}
FORINA_HIGH = ['Flavonoides', 'OD280/OD315', 'Prolina', 'Matiz', 'Fenóis totais', 'Álcool', 'Intensidade de cor']
# References of the Wine reading (inserted in the bibliography by build when missing).
WINE_BIB = (
    '\\bibitem{forina1986} M. Forina, C. Armanino, M. Castino e M. Ubigli. Multivariate data analysis as a '
    'discriminating method of the origin of wines. \\textit{Vitis}, 25, 189--201, 1986. '
    '\\url{https://doi.org/10.5073/vitis.1986.25.189-201}.\n'
    '\\bibitem{guaita2019} M. Guaita e A. Bosso. Polyphenolic characterization of grape skins and seeds of four '
    'Italian red cultivars at harvest and after fermentative maceration. \\textit{Foods}, 8(9), 395, 2019. '
    '\\url{https://doi.org/10.3390/foods8090395}.\n'
    '\\bibitem{rolle2007} L. Rolle e S. Guidoni. Color and anthocyanin evaluation of red winegrapes by CIE $L^*$, '
    '$a^*$, $b^*$ parameters. \\textit{Journal International des Sciences de la Vigne et du Vin} (atual '
    '\\textit{OENO One}), 41(4), 193--201, 2007. \\url{https://doi.org/10.20870/oeno-one.2007.41.4.838}.\n'
    '\\bibitem{cravero2023} M. C. Cravero, F. Bonello, A. Asproudi, S. Gianotti, M. Ronco e M. Petrozziello. '
    'Sensory profile of Monferace wine: an ``old-style\'\' vinification approach for Grignolino, a red indigenous '
    'Italian variety. \\textit{Beverages}, 9(2), 46, 2023. \\url{https://doi.org/10.3390/beverages9020046}.\n'
    '\\bibitem{ough1968} C. S. Ough. Proline content of grapes and wines. \\textit{Vitis}, 7, 321--331, 1968. '
    '\\url{https://doi.org/10.5073/vitis.1968.7.321-332}.\n')


def _join(items):
    items = list(items)
    return items[0] if len(items) == 1 else ', '.join(items[:-1]) + ' e ' + items[-1]


def _bold_max(values, fmt='{:.4f}'):
    """Formats a vector, with its largest finite value in bold."""
    v = np.asarray(values, dtype=float)
    top = np.nanargmax(v) if np.isfinite(v).any() else -1
    return [('--' if not np.isfinite(x) else (f'\\textbf{{{fmt.format(x)}}}' if q == top else fmt.format(x)))
            for q, x in enumerate(v)]


def interpretation_study(rdf, conds, S):
    """Section 4 of Pimentel & de Souza (2016) adapted to the proposals (methods/RMFCM.py,
    interpretation_indices), in condition P9: R of both proposals on every dataset without
    categorical variables, and the full interpretation (partition, clusters, cluster x variable)
    of dataset INTERP_ID. Reads results_real/interpretation/<METHOD>_P9.json."""
    p9 = conds[-1]
    P = COND_SHORT[p9]
    data = {}
    for m in PROPOSED:
        path = INTERP_DIR / f'{m}_{P}.json'
        if not path.exists():
            return ('', f'Os índices de interpretação ainda não foram calculados (execute '
                        f'\\texttt{{interpretation\\_real.py}}; arquivo ausente: \\texttt{{{path.name.replace("_", chr(92) + "_")}}}).')
        data[m] = {int(k): v for k, v in json.loads(path.read_text(encoding='utf-8')).items()}
    names = S['names']
    ids = [i for i in S['cont_ids'] if all(i in data[m] for m in PROPOSED)]
    # The partitions must be those of the experiment (same ARI as results_real).
    ref_ari = rdf[(rdf.condition == p9)].set_index(['method', 'id'])['mean_ari']
    mism = [(m, i) for m in PROPOSED for i in ids if abs(data[m][i]['ARI'] - ref_ari.get((m, i), np.nan)) > 1e-9]
    if mism:
        print('WARNING: interpretation partitions differ from results_real in', mism)

    RM, AU = PROPOSED
    Rv = {m: {i: data[m][i]['R'] for i in ids} for m in PROPOSED}
    rows = []
    for i in ids:
        r, a = data[RM][i], data[AU][i]
        nm = f'\\textbf{{{names[i]}}}' if i == INTERP_ID else names[i]
        rows.append(f'{nm} & {r["n"]} & {r["p"]} & {r["c"]} & {a["lambda"]:.1e} & {r["R"]:.4f} & {a["R"]:.4f} & '
                    f'{r["ARI"]:.3f} & {a["ARI"]:.3f} \\\\')
    tab_R = table(
        f'Índice de heterogeneidade global $R=B/T$~\\eqref{{eq:interp-R}} da partição selecionada (menor $J$ em 200 '
        f'inicializações, a mesma das demais tabelas) do RMFCM ($\\lambda=0.001$) e do Auto-RMFCM ($\\lambda_A$) em cada '
        f'base sem variáveis categóricas, condição {P} ({cond_tt(p9)}), com o ARI da mesma partição. $R$ descreve a '
        f'partição de cada método e não se compara entre métodos ou valores de $\\lambda$ '
        f'(Seção~\\ref{{sec:interpretacao}}). Em negrito, a base usada na interpretação.', 'tab:interp-R',
        'Base & $n$ & $p$ & $c$ & $\\lambda_A$ & $R$ RMFCM & $R$ Auto & ARI RMFCM & ARI Auto', rows, 'lrrrrrrrr')

    # ---- example dataset
    i0 = INTERP_ID
    if i0 not in ids:
        return tab_R, 'A base escolhida para a interpretação não está entre as bases completas sem variáveis categóricas.'
    import datasets_real
    from scipy.optimize import linear_sum_assignment
    info = INTERP_INFO[i0]
    E = {m: data[m][i0] for m in PROPOSED}
    p, c = E[RM]['p'], E[RM]['c']
    var = info['vars']
    if len(var) != p:
        raise ValueError(f'INTERP_INFO[{i0}] has {len(var)} variables, the clustered data have {p}.')
    with contextlib.redirect_stdout(io.StringIO()):
        X, ref, _, _ = datasets_real.selectDataset(i0, dict(study_conditions())[p9])
    X, ref = np.asarray(X, float), np.asarray(ref).astype(str)
    raw = np.asarray(datasets_real._RAW_CACHE[i0][0], float)
    raw = raw[:, raw.var(axis=0) > 0]
    classes = E[RM]['classes']
    cname = lambda k: info['classes'].get(k, f'classe {k}')
    size = {k: int(np.sum(ref == k)) for k in classes}
    cmean = np.array([X[ref == k].mean(axis=0) for k in classes])          # (K, p), z-scores

    # Clusters ordered by the class they match (Hungarian assignment on the contingency table),
    # so that G_q of both methods refers to the same class.
    order, match = {}, {}
    for m in PROPOSED:
        cont = np.asarray(E[m]['contingency'], float)
        if cont.shape[0] == cont.shape[1]:
            r_, k_ = linear_sum_assignment(-cont)
            cls = dict(zip(r_, k_))
        else:
            cls = {q: int(np.argmax(cont[q])) for q in range(cont.shape[0])}
        order[m] = sorted(range(c), key=lambda q: (cls[q], q))
        match[m] = [cls[q] for q in order[m]]
    A = {m: {key: np.asarray(E[m][key], float)[order[m]] for key in
             ['T_rel', 'J_rel', 'B_rel', 'COR_ij', 'CTR_ij', 'CE_ij', 'prototypes', 'mass']} for m in PROPOSED}
    for m in PROPOSED:
        A[m].update({key: np.asarray(E[m][key], float) for key in ['COR_j', 'CTR_j', 'center']})
        A[m]['cont'] = np.asarray(E[m]['contingency'], int)[order[m]]
    glab = {m: [f'G{q + 1} ({cname(classes[match[m][q]])})' for q in range(c)] for m in PROPOSED}
    G = [f'G{q + 1}' for q in range(c)]
    short = {RM: 'RMFCM', AU: 'Auto-RMFCM'}

    # Table: global sums of squares (Table 14 of the paper)
    tab_glob = table(
        f'{names[i0]}, condição {P}: somas de quadrados~\\eqref{{eq:interp-T}}--\\eqref{{eq:interp-JB}} e índice de '
        f'heterogeneidade global $R$ de cada proposto, com $T=J+B$ (Proposição 12) e $J$ igual ao critério '
        f'minimizado.', 'tab:interp-global', 'Método & $\\lambda$ & $T$ & $J$ & $B$ & $R$ & ARI',
        [f'{short[m]} & {E[m]["lambda"]:.2e} & {E[m]["T"]:.3f} & {E[m]["J"]:.4f} & {E[m]["B"]:.3f} & '
         f'{E[m]["R"]:.4f} & {E[m]["ARI"]:.3f} \\\\' for m in PROPOSED], 'lrrrrrr', '\\small')

    # Table: contingency with the classes
    crow = []
    for m in PROPOSED:
        for q in range(c):
            crow.append(f'{short[m] if q == 0 else ""} & {G[q]} & ' + ' & '.join(str(x) for x in A[m]['cont'][q]) +
                        f' & {A[m]["cont"][q].sum()} \\\\')
        crow.append('\\midrule' if m != PROPOSED[-1] else '')
    tab_cont = table(
        f'{names[i0]}, condição {P}: grupos da partição rígida de cada proposto contra as classes. Os grupos foram '
        f'numerados pela classe que lhes corresponde (atribuição de máxima concordância), para que G$q$ designe a mesma '
        f'classe nos dois métodos e nas tabelas seguintes.', 'tab:interp-cont',
        'Método & Grupo & ' + ' & '.join(f'{cname(k)} ({size[k]})' for k in classes) + ' & Total',
        [r for r in crow if r], 'll' + 'r' * (len(classes) + 1), '\\small')

    # Table: COR(j), CTR(j) (Table 15 of the paper)
    corj = {m: _bold_max(A[m]['COR_j']) for m in PROPOSED}
    ctrj = {m: _bold_max(A[m]['CTR_j']) for m in PROPOSED}
    tab_var = table(
        f'{names[i0]}, condição {P}: qualidade da partição segundo cada variável, $COR(j)=B_j/T_j$, e contribuição '
        f'relativa da variável à separação dos protótipos, $CTR(j)=B_j/B$~\\eqref{{eq:interp-R}}. Em negrito, o maior '
        f'valor de cada coluna.', 'tab:interp-var',
        ' & & \\multicolumn{2}{c}{RMFCM} & \\multicolumn{2}{c}{Auto-RMFCM} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n'
        '$j$ & Variável & $COR(j)$ & $CTR(j)$ & $COR(j)$ & $CTR(j)$',
        [f'{j + 1} & {var[j]} & {corj[RM][j]} & {ctrj[RM][j]} & {corj[AU][j]} & {ctrj[AU][j]} \\\\' for j in range(p)],
        'rlrrrr', '\\small')

    # Table: prototypes and class means (z-scores), with the mean and sd of the raw variable
    prow = []
    for j in range(p):
        vals = ([f'{A[m]["prototypes"][q, j]:+.2f}' for m in PROPOSED for q in range(c)] +
                [f'{cmean[k, j]:+.2f}' for k in range(len(classes))])
        prow.append(f'{j + 1} & {var[j]} & {raw[:, j].mean():.2f} & {raw[:, j].std():.2f} & ' + ' & '.join(vals) + ' \\\\')
    K = len(classes)
    tab_proto = table(
        f'{names[i0]}, condição {P}: protótipos $v_{{ij}}$ de cada proposto e médias das classes, no espaço de '
        f'agrupamento (z-escore: desvios-padrão em relação à média da base; o valor original é média $+$ '
        f'$v_{{ij}}\\times$ d.p.). Média e d.p. na unidade original. Os rótulos só entram nas médias das classes' +
        (', em que C$q$ é a cultivar $q$.' if all(cname(k).startswith('cultivar ') for k in classes) else '.'),
        'tab:interp-proto',
        f' & & & & \\multicolumn{{{c}}}{{c}}{{RMFCM}} & \\multicolumn{{{c}}}{{c}}{{Auto-RMFCM}} & '
        f'\\multicolumn{{{K}}}{{c}}{{Médias das classes}} \\\\\n'
        f'\\cmidrule(lr){{5-{4 + c}}}\\cmidrule(lr){{{5 + c}-{4 + 2 * c}}}\\cmidrule(lr){{{5 + 2 * c}-{4 + 2 * c + K}}}\n'
        '$j$ & Variável & Média & D.p. & ' + ' & '.join(G * 2) + ' & ' +
        ' & '.join(cname(k).replace('cultivar ', 'C') for k in classes),
        prow, 'rlrr' + 'r' * (2 * c + K), '\\scriptsize')

    # Table: T(i), B(i), J(i) (Table 16 of the paper)
    gcols = {m: [_bold_max(A[m][key]) for key in ['T_rel', 'B_rel', 'J_rel']] for m in PROPOSED}
    tab_grp = table(
        f'{names[i0]}, condição {P}: contribuições relativas de cada grupo à soma de quadrados total, intergrupos e '
        f'intragrupos, $T(i)$, $B(i)$ e $J(i)$~\\eqref{{eq:interp-grupo}}. Em negrito, o maior valor de cada coluna.',
        'tab:interp-grupo',
        ' & \\multicolumn{3}{c}{RMFCM} & \\multicolumn{3}{c}{Auto-RMFCM} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n'
        'Grupo & $T(i)$ & $B(i)$ & $J(i)$ & $T(i)$ & $B(i)$ & $J(i)$',
        [f'{glab[RM][q]} & ' + ' & '.join(col[q] for col in gcols[RM]) + ' & ' +
         ' & '.join(col[q] for col in gcols[AU]) + ' \\\\' for q in range(c)], 'lrrrrrr', '\\small')

    # Tables: COR(i,j), CTR(i,j), CE(i,j) (Tables 17-19 of the paper)
    tabs_ij = ''
    for m in PROPOSED:
        cols = [_bold_max(A[m][key][q]) for q in range(c) for key in ['COR_ij', 'CTR_ij', 'CE_ij']]
        tabs_ij += table(
            f'{names[i0]}, condição {P}, {short[m]}: índices por grupo e variável~\\eqref{{eq:interp-ij}}, '
            f'$COR(i,j)=B_{{ij}}/T_j$, $CTR(i,j)=B_{{ij}}/B_i$ e $CE(i,j)=B_{{ij}}/B$. Em negrito, o maior valor de '
            f'cada coluna.', f'tab:interp-ij-{m}',
            ' & & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{{glab[m][q]}}}' for q in range(c)) + ' \\\\\n' +
            ''.join(f'\\cmidrule(lr){{{3 + 3 * q}-{5 + 3 * q}}}' for q in range(c)) + '\n'
            '$j$ & Variável & ' + ' & '.join(['$COR$ & $CTR$ & $CE$'] * c),
            [f'{j + 1} & {var[j]} & ' + ' & '.join(col[j] for col in cols) + ' \\\\' for j in range(p)],
            'rl' + 'r' * (3 * c), '\\scriptsize')

    S['interp'] = {'data': data, 'ids': ids, 'R': Rv, 'E': E, 'A': A, 'glab': glab, 'var': var, 'classes': classes,
                   'match': match, 'size': size, 'cmean': cmean, 'cname': cname, 'P': P, 'info': info,
                   'mism': mism, 'short': short}
    return (tab_R + tab_glob + tab_cont + tab_var + tab_proto + tab_grp + tabs_ij), interp_text(S)


def interp_text(S):
    it = S['interp']
    names, ids, data, E, A = S['names'], it['ids'], it['data'], it['E'], it['A']
    RM, AU = PROPOSED
    short, var, glab, P = it['short'], it['var'], it['glab'], it['P']
    i0 = INTERP_ID
    c, p = E[RM]['c'], E[RM]['p']
    gl = lambda m, q: glab[m][q]
    out = []

    # ---- screening of R over the datasets of P9
    hi = {m: [i for i in ids if data[m][i]['R'] >= 0.9] for m in PROPOSED}
    med = {m: float(np.median([data[m][i]['R'] for i in ids])) for m in PROPOSED}
    degen = [(m, i) for m in PROPOSED for i in ids if data[m][i]['R'] > 0.9999 and data[m][i]['J'] < 1e-9 * max(data[m][i]['T'], 1)]
    low = [i for i in ids if any(data[m][i]['R'] < 0.05 for m in PROPOSED)]
    hiR_loARI = [(m, i) for m in PROPOSED for i in ids if data[m][i]['R'] >= 0.9 and data[m][i]['ARI'] < 0.1
                 and (m, i) not in degen]
    s = (f'Os índices da Seção~\\ref{{sec:interpretacao}} foram calculados, na condição {P}, para a partição '
         f'selecionada de cada proposto em cada uma das {len(ids)} bases sem variáveis categóricas '
         f'(\\texttt{{interpretation\\_real.py}}, com as mesmas inicializações do experimento'
         + ('; o ARI reproduz o valor registrado em todas as bases' if not it['mism'] else
            f'; atenção: o ARI difere do registrado em {len(it["mism"])} casos') +
         f'). A Tabela~\\ref{{tab:interp-R}} mostra que $R\\geq0.9$ em {len(hi[RM])} bases para o RMFCM e em '
         f'{len(hi[AU])} para o Auto-RMFCM, com medianas {med[RM]:.3f} e {med[AU]:.3f}. ')
    if hiR_loARI:
        s += ('Um valor alto de $R$ não implica concordância com as classes: ' +
              '; '.join(f'{names[i]} ({short[m]}, $R={data[m][i]["R"]:.3f}$, ARI $={data[m][i]["ARI"]:.3f}$)'
                        for m, i in hiR_loARI[:4]) + '. ')
    if low:
        def low_case(i):
            ms = [m for m in PROPOSED if data[m][i]['R'] < 0.05]
            who = 'nos dois propostos' if len(ms) == 2 else f'no {short[ms[0]]}'
            return f'{names[i]} ({who}, ARI de ' + ' e '.join(f'{data[m][i]["ARI"]:.3f}' for m in ms) + ')'
        s += (f'Em sentido oposto, $R<0.05$ em {_join([low_case(i) for i in low])}: os protótipos quase coincidem com '
              f'o centro global, e quase toda a soma de quadrados é intragrupo, embora o ARI não seja nulo em todas; '
              f'$R$ e o ARI medem aspectos diferentes da partição. ')
    for m, i in degen:
        other = AU if m == RM else RM
        s += (f'Em {names[i]}, o {short[m]} tem $\\lambda={data[m][i]["lambda"]:g}$' +
              (' (todas as variáveis têm MAD nulo) e equivale ao MFCM' if data[m][i]['lambda'] == 0 else '') +
              f': $J=0$ e $R=1$ com ARI $={data[m][i]["ARI"]:.3f}$, exatamente o caso degenerado da Proposição 13; '
              f'o {short[other]}, com $\\lambda={data[other][i]["lambda"]:.3g}$, tem $R={data[other][i]["R"]:.3f}$ na '
              f'mesma base. ')
    out.append(s.strip())

    # ---- choice of the example
    mn = {i: min(data[m][i]['R'] for m in PROPOSED) for i in ids if (RM, i) not in degen and (AU, i) not in degen}
    rank = {m: 1 + sum(data[m][j]['R'] > data[m][i0]['R'] for j in ids) for m in PROPOSED}
    above = sorted([i for i in mn if mn[i] > mn[i0]], key=lambda i: -mn[i])
    s = (f'Para a interpretação, escolheu-se a base {names[i0]}: os dois propostos têm $R$ alto '
         f'({E[RM]["R"]:.4f} e {E[AU]["R"]:.4f}, nas posições {rank[RM]} e {rank[AU]} da ordem decrescente entre as '
         f'{len(ids)} bases), a partição concorda com as classes (ARI de {E[RM]["ARI"]:.3f} e {E[AU]["ARI"]:.3f}), o '
         f'que permite conferir os perfis dos grupos com elas, e $p={p}$ e $c={c}$ são próximos do exemplo '
         f'de~\\cite{{pimentel2016}} (Abalone, $p=8$, $c=3$). ')
    if above:
        def why(i):
            ari = max(data[m][i]['ARI'] for m in PROPOSED)
            if ari < 0.3:
                return f'cuja partição não corresponde às classes (ARI de no máximo {ari:.3f})'
            if data[RM][i]['p'] < 8:
                return f'com apenas {data[RM][i]["p"]} variáveis'
            return f'com ARI de {data[RM][i]["ARI"]:.3f} e {data[AU][i]["ARI"]:.3f} e $p={data[RM][i]["p"]}$'
        s += ('O menor dos dois $R$ é maior que o de ' + names[i0] + ' em ' +
              _join([f'{names[i]} ($\\min R={mn[i]:.3f}$), {why(i)}' for i in above]) + '. ')
    s += ('A escolha foi feita depois de calculados os índices e tem caráter ilustrativo, como o exemplo do artigo '
          'original; não é uma avaliação dos métodos.')
    out.append(s)

    # ---- the dataset and the partition
    cls, size, cname, match = it['classes'], it['size'], it['cname'], it['match']
    about = it['info']['about'].format(n=E[RM]['n'], p=p,
                                       sizes=_join([f'{cname(k)} ({size[k]} vinhos)' for k in cls]))
    corr = {m: ', '.join(f'{A[m]["cont"][q, match[m][q]]}/{size[cls[match[m][q]]]}' for q in range(c)) for m in PROPOSED}
    out.append(
        f'\\paragraph{{Base e partição.}} {about} Em {P}, as variáveis são padronizadas; os protótipos estão em '
        f'desvios-padrão (Tabela~\\ref{{tab:interp-proto}}). Cada grupo dos dois propostos corresponde a uma classe '
        f'(Tabela~\\ref{{tab:interp-cont}}): G1, \\ldots, G{c} contêm, respectivamente, {corr[RM]} objetos de suas '
        f'classes no RMFCM e {corr[AU]} no Auto-RMFCM.')

    # ---- partition indices
    def top(vec, k=3, rev=True):
        v = np.asarray(vec, float)
        o = [j for j in np.argsort(-v if rev else v) if np.isfinite(v[j])]
        return o[:k]
    tv = lambda m, key, j: f'{var[j]} ({A[m][key][j]:.3f})'
    lam_up = E[AU]['lambda'] > E[RM]['lambda']
    s = (f'\\paragraph{{Partição.}} $R={E[RM]["R"]:.4f}$ no RMFCM e ${E[AU]["R"]:.4f}$ no Auto-RMFCM '
         f'(Tabela~\\ref{{tab:interp-global}})' +
         (': nos dois casos, os objetos são bem representados pelos protótipos de seus grupos. '
          if min(E[m]['R'] for m in PROPOSED) >= 0.8 else '. ') +
         f'Os dois valores não ordenam os métodos: $T$ é calculado com os pesos de cada partição '
         f'({E[RM]["T"]:.2f} e {E[AU]["T"]:.2f})' +
         (f', e o $\\lambda$ {"maior" if lam_up else "menor"} do Auto-RMFCM {"aumenta" if lam_up else "diminui"} o peso '
          f'da componente euclidiana, que não concentra a massa nas coordenadas próximas dos protótipos. '
          if E[AU]['lambda'] != E[RM]['lambda'] else '. '))
    for m in PROPOSED:
        lo_, hi_ = top(A[m]['COR_j'], 2, False), top(A[m]['COR_j'], 3)
        ct = top(A[m]['CTR_j'], 3)
        floor_ = A[m]['COR_j'][lo_[0]]
        s += (f'No {short[m]}, $COR(j)$ vai de {floor_:.3f} ({var[lo_[0]]}) a {A[m]["COR_j"][hi_[0]]:.3f} '
              f'({var[hi_[0]]})' +
              (f': todas as variáveis contribuem para a qualidade da partição, e as de menor $COR(j)$ são '
               if floor_ >= 0.8 else '; as variáveis menos úteis para a qualidade da partição são ') +
              f'{_join([tv(m, "COR_j", j) for j in lo_])}, e as mais úteis, {_join([tv(m, "COR_j", j) for j in hi_])}. '
              f'As maiores contribuições à separação dos protótipos, $CTR(j)$, são de {_join([tv(m, "CTR_j", j) for j in ct])}, '
              f'que somam {sum(A[m]["CTR_j"][j] for j in ct):.3f} de $B$. ')
    common = [j for j in top(A[RM]['CTR_j'], 5) if j in top(A[AU]['CTR_j'], 5)]
    if common:
        s += (f'Entre as cinco maiores $CTR(j)$ de cada método, {_join([var[j] for j in common])} '
              f'{"é comum" if len(common) == 1 else "são comuns"} aos dois.')
    out.append(s.strip())

    # ---- cluster indices
    s = '\\paragraph{Grupos.} Na Tabela~\\ref{tab:interp-grupo}, '
    parts = []
    for m in PROPOSED:
        b, j_ = A[m]['B_rel'], A[m]['J_rel']
        parts.append(
            f'no {short[m]}, o grupo mais afastado do centro global é {gl(m, int(np.argmax(b)))}, com $B(i)={b.max():.3f}$, '
            f'e o mais próximo, {gl(m, int(np.argmin(b)))}, com ${b.min():.3f}$; o mais heterogêneo é '
            f'{gl(m, int(np.argmax(j_)))}, com $J(i)={j_.max():.3f}$, e o mais homogêneo, {gl(m, int(np.argmin(j_)))}, '
            f'com ${j_.min():.3f}$')
    s += '; '.join(parts) + '. '
    same_b = list(np.argsort(A[RM]['B_rel'])) == list(np.argsort(A[AU]['B_rel']))
    s += 'A ordenação dos grupos por $B(i)$ é a mesma nos dois métodos' if same_b else \
        'A ordenação dos grupos por $B(i)$ muda entre os métodos'
    follows = all(list(np.argsort(A[m]['T_rel'])) == list(np.argsort(A[m]['B_rel'])) for m in PROPOSED)
    s += ((f', e $T(i)$ segue a mesma ordem, porque $B$ é {100 * E[RM]["B"] / E[RM]["T"]:.0f}\\% de $T$ no RMFCM e '
           f'{100 * E[AU]["B"] / E[AU]["T"]:.0f}\\% no Auto-RMFCM. ') if follows else '. ')
    jlo = min(A[m]['J_rel'].min() for m in PROPOSED)
    jhi = max(A[m]['J_rel'].max() for m in PROPOSED)
    s += (f'Os valores de $J(i)$ ficam entre {jlo:.3f} e {jhi:.3f}' +
          (f', próximos de $1/{c}$: a heterogeneidade interna está distribuída de forma equilibrada entre os grupos.'
           if jhi - jlo < 0.1 else '.'))
    out.append(s)

    # ---- cluster x variable indices
    for m in PROPOSED:
        a = A[m]
        cor_top = [int(np.nanargmax(a['COR_ij'][q])) for q in range(c)]
        ctr_top = [int(np.nanargmax(a['CTR_ij'][q])) for q in range(c)]
        qe, je = np.unravel_index(int(np.nanargmax(a['CE_ij'])), a['CE_ij'].shape)
        s = (f'\\paragraph{{Grupos e variáveis, {short[m]}.}} Na Tabela~\\ref{{tab:interp-ij-{m}}}, o maior $COR(i,j)$ '
             f'de cada grupo é o de ' +
             _join([f'{var[cor_top[q]]} em G{q + 1} (${a["COR_ij"][q, cor_top[q]]:.3f}$)' for q in range(c)]) +
             ': é nessas variáveis que o afastamento do protótipo do grupo em relação ao centro global explica a maior '
             'parcela da dispersão total da variável, isto é, que o grupo mais se distingue. '
             'A variável que mais contribui para separar cada grupo, pelo $CTR(i,j)$, é ' +
             _join([f'{var[ctr_top[q]]} em G{q + 1} (${a["CTR_ij"][q, ctr_top[q]]:.3f}$)' for q in range(c)]) +
             f'. O par de maior contribuição a toda a separação é {var[je]} em G{qe + 1} ($CE={a["CE_ij"][qe, je]:.3f}$).')
        out.append(s)

    # ---- profiles of the clusters, checked against the class means
    cmean, cut = it['cmean'], INTERP_PROFILE
    s = (f'\\paragraph{{Perfis dos grupos.}} Os protótipos da Tabela~\\ref{{tab:interp-proto}} descrevem cada grupo pelas '
         f'variáveis em que se afastam da média da base em pelo menos {cut} desvio-padrão. No RMFCM: ')
    prof = []
    for q in range(c):
        v = A[RM]['prototypes'][q]
        up = [j for j in np.argsort(-v) if v[j] >= cut]
        dn = [j for j in np.argsort(v) if v[j] <= -cut]
        txt = []
        if up:
            txt.append('acima em ' + _join([f'{var[j]} (${v[j]:+.2f}$)' for j in up]))
        if dn:
            txt.append('abaixo em ' + _join([f'{var[j]} (${v[j]:+.2f}$)' for j in dn]))
        prof.append(f'{gl(RM, q)}, ' + ('; '.join(txt) if txt else 'sem afastamentos desse porte'))
    s += '; '.join(prof) + '. '
    agree = {}
    for m in PROPOSED:
        ok = tot = 0
        for q in range(c):
            k = match[m][q]
            sel = np.abs(cmean[k]) >= cut
            tot += int(sel.sum())
            ok += int(np.sum(np.sign(A[m]['prototypes'][q][sel]) == np.sign(cmean[k][sel])))
        agree[m] = (ok, tot)
    s += (f'Nas variáveis em que a média da classe correspondente se afasta da média da base em pelo menos {cut} '
          f'desvio-padrão, o sinal do protótipo coincide com o da média da classe em {agree[RM][0]} de {agree[RM][1]} '
          f'casos no RMFCM e em {agree[AU][0]} de {agree[AU][1]} no Auto-RMFCM')
    s += (': os grupos reproduzem as diferenças entre as classes.'
          if all(agree[m][1] and agree[m][0] >= 0.9 * agree[m][1] for m in PROPOSED) else '.')
    gap = {m: float(np.max(np.abs(A[m]['prototypes'] - cmean[match[m]]))) for m in PROPOSED}
    jq = {m: np.unravel_index(int(np.argmax(np.abs(A[m]['prototypes'] - cmean[match[m]]))), (c, p)) for m in PROPOSED}
    s += (' As magnitudes, porém, não são as médias das classes: a maior diferença entre protótipo e média da classe é '
          + _join([f'{gap[m]:.2f} desvio-padrão no {short[m]} ({var[jq[m][1]]}, G{jq[m][0] + 1})' for m in PROPOSED]) +
          ', porque o protótipo é a média ponderada pelos pesos $w_{ijk}$, e não a média dos objetos do grupo.')
    out.append(s)

    # ---- the masses omega_ij (particularity (i) of Section sec:interpretacao)
    if all('mass' in E[m] for m in PROPOSED):
        share = {m: A[m]['mass'] / A[m]['mass'].sum(axis=1, keepdims=True) for m in PROPOSED}
        q0, j0 = np.unravel_index(int(np.argmax(share[RM])), share[RM].shape)
        k0 = match[RM][q0]
        rk = lambda m, q, j: 1 + int(np.sum(A[m]['CTR_ij'][q] > A[m]['CTR_ij'][q, j]))
        qa = match[AU].index(k0) if k0 in match[AU] else q0
        s = (f'\\paragraph{{Massas por variável.}} A particularidade (i) da Seção~\\ref{{sec:interpretacao}} aparece '
             f'nesta base. No RMFCM, a maior parcela da massa de um grupo em uma única variável é a de {var[j0]} em '
             f'{gl(RM, q0)}: ${share[RM][q0, j0]:.3f}$ de $\\sum_j\\omega_{{ij}}$, contra $1/{p}={1 / p:.3f}$ se a massa '
             f'fosse uniforme. O protótipo nessa variável é ${A[RM]["prototypes"][q0, j0]:+.2f}$, contra '
             f'${cmean[k0, j0]:+.2f}$ na média da classe {cname(it["classes"][k0])}; {var[j0]} ' +
             ('é a variável de maior' if rk(RM, q0, j0) == 1 else f'ocupa a posição {rk(RM, q0, j0)} entre os') +
             f' $CTR(i,j)$ do grupo (${A[RM]["CTR_ij"][q0, j0]:.3f}$) e tem $CTR(j)={A[RM]["CTR_j"][j0]:.3f}$. '
             f'No Auto-RMFCM, a parcela de {var[j0]} em {gl(AU, qa)} é ${share[AU][qa, j0]:.3f}$, o protótipo é '
             f'${A[AU]["prototypes"][qa, j0]:+.2f}$ e $CTR(j)={A[AU]["CTR_j"][j0]:.3f}$. A contribuição de uma variável '
             f'à separação reflete, portanto, também a concentração das pertinências do grupo nessa variável, e não '
             f'apenas a distância entre médias.')
        if lam_up and share[AU][qa, j0] < share[RM][q0, j0]:
            s += (' Com o $\\lambda$ maior do Auto-RMFCM, a parcela $\\lambda\\sum_k(\\sum_\\ell u_{i\\ell k})^m$ de '
                  '$\\omega_{ij}$, comum a todas as variáveis do grupo, pesa mais, e a concentração em ' + var[j0] +
                  ' é menor.')
        out.append(s)

    if i0 == 8:
        out.extend(interp_literature_wine(S))

    out.append('\\paragraph{Alcance.} Os índices descrevem a partição de cada método no espaço em que ela foi obtida; '
               'o exemplo é de uma única base, escolhida depois do cálculo de $R$, e não sustenta conclusões gerais sobre '
               'os métodos. A leitura por variável depende da padronização de ' + P + ', que dá a todas as variáveis a '
               'mesma dispersão marginal.' +
               (' Os trabalhos enológicos citados analisam uvas~\\cite{guaita2019,rolle2007} e vinhos de outro '
                'estilo~\\cite{cravero2023} décadas depois dos vinhos da base (safras de 1970 a 1979), ou cultivares da '
                'Califórnia~\\cite{ough1968}: a concordância com eles é de sentido, não de magnitude, e não valida os '
                'métodos.' if i0 == 8 else ''))
    return '\n\n'.join(out)


def interp_literature_wine(S):
    """Wine (INTERP_ID == 8): reads the clusters against the study that produced the data (Forina et al., 1986)
    and the literature on the three cultivars. The cited values are fixed; the values of the partition come
    from S. A sentence that links the two is written only when the partition supports it; otherwise a WARNING
    is printed and the sentence is left out."""
    it = S['interp']
    A, var, glab, match, cmean, cname, cls, short = (it[k] for k in ['A', 'var', 'glab', 'match', 'cmean', 'cname',
                                                                     'classes', 'short'])
    RM, AU = PROPOSED
    c, cut, F, hi = len(glab[RM]), INTERP_PROFILE, FORINA_FISHER, set(FORINA_HIGH)
    J = {v: j for j, v in enumerate(var)}
    g = {m: {cname(cls[match[m][q]]): q for q in range(c)} for m in PROPOSED}      # cultivar -> group, per method
    if (any(set(g[m]) != {'Barolo', 'Grignolino', 'Barbera'} for m in PROPOSED) or any(v not in J for v in F) or
            any(glab[RM][g[RM][n]] != glab[AU][g[AU][n]] for n in g[RM])):
        print('WARNING (Wine literature): paragraphs left out, classes or variables not as expected')
        return []
    warn = lambda msg: print('WARNING (Wine literature):', msg)
    kc = {cname(k): i for i, k in enumerate(cls)}
    cm = lambda n, v: cmean[kc[n], J[v]]                                    # class mean (z-score)
    pr = lambda m, n, v: A[m]['prototypes'][g[m][n], J[v]]                 # prototype of the cultivar's group
    G = lambda n: glab[RM][g[RM][n]]                                         # same label in both methods
    topk = lambda vec, k: [int(j) for j in np.argsort(-np.asarray(vec, float))[:k]]
    t3 = {m: [topk(A[m]['CTR_ij'][q], 3) for q in range(c)] for m in PROPOSED}
    ctop = {m: [int(np.nanargmax(A[m]['COR_ij'][q])) for q in range(c)] for m in PROPOSED}
    lst = lambda m, n: _join([var[j] for j in t3[m][g[m][n]]])
    rank = lambda m, n, v: 1 + int(np.sum(A[m]['CTR_ij'][g[m][n]] > A[m]['CTR_ij'][g[m][n], J[v]]))
    both = lambda f: f(RM) and f(AU)
    pp = lambda n, v: f'${pr(RM, n, v):+.2f}$ e ${pr(AU, n, v):+.2f}$'
    out = []

    # ---- the variables of the partition against the original study
    s = ('\\paragraph{Comparação com o estudo original.} Forina et al.~\\cite{forina1986} ordenaram as 28 variáveis do '
         'estudo pelo peso de Fisher, razão entre as variâncias entre e dentro das classes (Tabela 2 daquele artigo). '
         f'Entre as {len(var)} variáveis desta base, os maiores pesos no conjunto das três classes são os de ' +
         _join([f'{v} ({F[v][0]:.2f})' for v in FORINA_HIGH]) +
         '; elas estão entre as nove variáveis de alto poder discriminante univariado do estudo (as outras duas não '
         'estão nesta base), e os autores observam que os compostos fenólicos estão amplamente representados entre as '
         'variáveis selecionadas. No mesmo estudo, OD280/OD315 se correlaciona com Flavonoides ($r=0.78$) e com Fenóis '
         'totais ($r=0.70$). ')
    out5 = {m: [var[j] for j in topk(A[m]['CTR_j'], 5) if var[j] not in hi] for m in PROPOSED}
    s += ('Nos propostos, das cinco maiores $CTR(j)$ (Tabela~\\ref{tab:interp-var}), ' +
          _join([f'{5 - len(out5[m])} no {short[m]}' for m in PROPOSED]) + ' estão entre essas sete')
    exc = [f'{v} no {short[m]}' for m in PROPOSED for v in out5[m]]
    s += (f'; {"a exceção é" if len(exc) == 1 else "as exceções são"} {_join(exc)}' if exc else '') + '. '
    tot = sum(len(t3[m][q]) for m in PROPOSED for q in range(c))
    exg = {}                                         # (variable, method) -> groups whose top 3 CTR(i,j) include it
    for m in PROPOSED:
        for q in range(c):
            for j in t3[m][q]:
                if var[j] not in hi:
                    exg.setdefault((var[j], m), []).append(f'G{q + 1}')
    nex = sum(len(v) for v in exg.values())
    s += (f'Das três maiores $CTR(i,j)$ de cada grupo, nos dois métodos, {tot - nex} de {tot} estão entre elas' +
          (f'; {"a exceção é" if nex == 1 else "as exceções são"} ' +
           _join([f'{v} em {_join(gs)} do {short[m]}' for (v, m), gs in exg.items()]) if exg else '') + '. ')
    if 'Magnésio' in {v for vs in out5.values() for v in vs} | {v for v, _ in exg}:
        s += ('Magnésio não está entre as variáveis de alto poder discriminante, e os autores lembram que os '
              'constituintes inorgânicos se relacionam, em parte, com a composição do solo; seu destaque no RMFCM não '
              'tem apoio no estudo original e é compatível com a concentração de massa descrita em \\emph{Massas por '
              'variável}.')
    out.append(s.strip())

    # ---- what separates each pair of cultivars
    pair = lambda col, vs: _join([f'{v} ({F[v][col]:.1f})' for v in vs])
    s = ('\\paragraph{Pares de cultivares.} Pelos pesos de Fisher de cada par de classes no estudo original, entre as '
         f'variáveis desta base, Barolo e Grignolino se separam sobretudo por {pair(1, ["Prolina", "Álcool", "Intensidade de cor"])}; Barolo e '
         f'Barbera, por {pair(2, ["Flavonoides", "OD280/OD315", "Fenóis totais", "Matiz"])}; Grignolino e Barbera, por '
         f'{pair(3, ["OD280/OD315", "Intensidade de cor", "Flavonoides", "Matiz"])}. Na análise de componentes '
         'principais, os autores associam a separação entre Grignolino e Barbera a um fator cromático, e a separação '
         'entre Barolo e Grignolino a um fator químico. ')
    sep_bb = {'Flavonoides', 'OD280/OD315', 'Fenóis totais', 'Matiz', 'Intensidade de cor'}
    ok_bb = both(lambda m: all(var[j] in sep_bb for j in t3[m][g[m]['Barbera']]))
    ok_gc = both(lambda m: var[ctop[m][g[m]['Grignolino']]] == 'Intensidade de cor')
    ok_ga = both(lambda m: {'Álcool', 'Prolina'} <= {var[j] for j in t3[m][g[m]['Grignolino']]})
    ok_lf = both(lambda m: {'Flavonoides', 'Fenóis totais'} <= {var[j] for j in t3[m][g[m]['Barolo']]})
    if ok_bb:
        s += (f'Nos índices por grupo e variável, as três maiores $CTR(i,j)$ de {G("Barbera")} são {lst(RM, "Barbera")} '
              f'no RMFCM e {lst(AU, "Barbera")} no Auto-RMFCM, todas entre as que separam a Barbera das outras duas '
              'cultivares. ')
    else:
        warn('top CTR(i,j) of the Barbera group outside the variables that separate Barbera')
    if ok_gc and ok_ga:
        s += (f'Em {G("Grignolino")}, o maior $COR(i,j)$ é o de Intensidade de cor nos dois métodos, variável do fator '
              'cromático que separa o Grignolino da Barbera, e Álcool e Prolina, que o separam do Barolo, estão entre as '
              f'três maiores $CTR(i,j)$ ({lst(RM, "Grignolino")} no RMFCM; {lst(AU, "Grignolino")} no Auto-RMFCM). ')
    else:
        warn('Grignolino group does not stand out in colour intensity / alcohol and proline')
    if ok_lf:
        s += (f'Em {G("Barolo")}, as três maiores $CTR(i,j)$ são {lst(RM, "Barolo")} no RMFCM e {lst(AU, "Barolo")} no '
              'Auto-RMFCM: Flavonoides e Fenóis totais, que separam o Barolo da Barbera, estão nas duas listas, e '
              'Prolina, que mais o separa do Grignolino, ocupa a posição '
              f'{rank(RM, "Barolo", "Prolina")} no RMFCM e {rank(AU, "Barolo", "Prolina")} no Auto-RMFCM.')
    else:
        warn('Barolo group does not stand out in flavonoids and total phenols')
    out.append(s.strip())

    # ---- what each group represents
    ph = ['Fenóis totais', 'Flavonoides', 'Proantocianidinas']
    ok_ph = (all(cm('Barolo', v) > 0 > cm('Barbera', v) for v in ph) and
             both(lambda m: all(pr(m, 'Barolo', v) > 0 > pr(m, 'Barbera', v) for v in ph)))
    ic = {m: [A[m]['prototypes'][q, J['Intensidade de cor']] for q in range(c)] for m in PROPOSED}
    ok_icmax = both(lambda m: int(np.argmax(ic[m])) == g[m]['Barbera'])
    ok_icmin = both(lambda m: int(np.argmin(ic[m])) == g[m]['Grignolino'])
    ok_hue = both(lambda m: [q for q in range(c) if abs(A[m]['prototypes'][q, J['Matiz']]) >= cut] == [g[m]['Barbera']])
    ok_pro = cm('Barolo', 'Prolina') > 0 > cm('Grignolino', 'Prolina')
    ok_low = both(lambda m: all(pr(m, 'Grignolino', v) <= -cut for v in ['Álcool', 'Prolina']))
    s = (f'\\paragraph{{O que cada grupo representa.}} \\emph{{{G("Barolo")}.}} O Barolo é um vinho de longo '
         'envelhecimento, elaborado com a Nebbiolo~\\cite{cravero2023}. Em uvas do Piemonte, Guaita e '
         'Bosso~\\cite{guaita2019} descrevem a Nebbiolo como pobre em antocianinas e rica em taninos, e a Barbera, ao '
         'contrário, como rica em antocianinas e pobre em taninos: nas cascas, 43.2 mg/g de proantocianidinas (massa '
         'seca) na Nebbiolo, contra 16.6 na Barbera, e 9.4 mg/g de antocianinas, contra 17.1; nas sementes, 125.4 contra '
         '85.2 mg/g de proantocianidinas. ')
    if ok_ph:
        s += ('Os grupos seguem o mesmo sentido: as médias das classes Barolo e Barbera estão, respectivamente, acima e abaixo '
              'da média da base em ' + _join([f'{v} (${cm("Barolo", v):+.2f}$ e ${cm("Barbera", v):+.2f}$)' for v in ph]) +
              f', e os protótipos de {G("Barolo")} e {G("Barbera")} têm os mesmos sinais nos dois métodos. ')
    else:
        warn('phenolic variables do not oppose the Barolo and Barbera groups')
    if ok_pro:
        s += (f'A Prolina é mais alta no Barolo (média da classe ${cm("Barolo", "Prolina"):+.2f}$) e mais baixa no '
              f'Grignolino (${cm("Grignolino", "Prolina"):+.2f}$); Ough~\\cite{{ough1968}} mostra, com cultivares da '
              'Califórnia, que o teor de prolina do mosto varia de forma marcada entre cultivares e aumenta com a '
              'maturação, o que é compatível com a Prolina como variável ligada à cultivar. ')
    else:
        warn('proline does not oppose Barolo and Grignolino')
    s += (f'\\emph{{{G("Barbera")}.}} Na casca da Barbera, predomina a malvidina-3-glicosídeo (42.5\\% das '
          'antocianinas monoméricas, contra 23.7\\% na Nebbiolo), e na da Nebbiolo, a peonidina-3-glicosídeo (48.7\\%, '
          'contra 6.9\\% na Barbera)~\\cite{guaita2019}; segundo Rolle e Guidoni~\\cite{rolle2007}, as antocianinas '
          'di-substituídas, como a peonidina, situam-se na região dos tons alaranjados do espaço CIELAB, e as '
          'tri-substituídas, como a malvidina, na região vermelho-violácea. ')
    if ok_icmax and ok_hue:
        s += ('O grupo é o de maior Intensidade de cor nos dois métodos (protótipos '
              f'{pp("Barbera", "Intensidade de cor")}; média da classe ${cm("Barbera", "Intensidade de cor"):+.2f}$) e o '
              f'único cujo protótipo se afasta da média em Matiz em pelo menos {cut} desvio-padrão '
              f'({pp("Barbera", "Matiz")}); no estudo original, o Matiz separa a Barbera do Barolo e do Grignolino (pesos '
              f'{F["Matiz"][2]:.1f} e {F["Matiz"][3]:.1f}), mas não Barolo e Grignolino ({F["Matiz"][1]:.1f}). ')
    else:
        warn('Barbera group is not the one of highest colour intensity / the only one apart in hue')
    s += (f'\\emph{{{G("Grignolino")}.}} Entre 18 cultivares tintas do Piemonte, a Grignolino teve o '
          'menor valor do índice de cor CIRWG (0.9, contra até 10.6), índice ligado linearmente ao teor de antocianinas '
          'da casca ($R^2=0.87$), e foi agrupada com a Nebbiolo pela cor da uva~\\cite{rolle2007}, o que é compatível com '
          'o peso nulo do Matiz entre Barolo e Grignolino; seus vinhos costumam ser consumidos jovens, no ano seguinte à '
          'produção~\\cite{cravero2023}. ')
    if ok_icmin and ok_low:
        s += ('O grupo é o de menor Intensidade de cor nos dois métodos (protótipos '
              f'{pp("Grignolino", "Intensidade de cor")}; média da classe '
              f'${cm("Grignolino", "Intensidade de cor"):+.2f}$) e está abaixo da média em Álcool '
              f'({pp("Grignolino", "Álcool")}) e Prolina ({pp("Grignolino", "Prolina")}), as variáveis que, no estudo '
              'original, mais o separam do Barolo.')
    else:
        warn('Grignolino group is not the one of lowest colour intensity / low in alcohol and proline')
    out.append(s.strip())

    # ---- readings without support in the cited works
    unsup = [(m, q, ctop[m][q]) for m in PROPOSED for q in range(c) if var[ctop[m][q]] not in hi]
    if unsup:
        byv = {}
        for m, q, j in unsup:
            byv.setdefault((q, j), []).append(m)
        items = []
        for (q, j), ms in byv.items():
            who = 'nos dois métodos' if len(ms) == 2 else f'no {short[ms[0]]}'
            vals = ' e '.join(f'${A[m]["COR_ij"][q, j]:.3f}$' for m in ms)
            items.append(f'{var[j]} em {glab[RM][q]}, {who} ({vals})')
        wv = sorted({var[j] for _, _, j in unsup}, key=lambda v: -F.get(v, (0,))[0])
        known = [v for v in wv if v in F]
        s = ('\\paragraph{Leituras sem apoio na literatura citada.} O maior $COR(i,j)$ de um grupo cai fora das variáveis '
             f'de alto poder discriminante em {_join(items)}. ')
        if known:
            s += ('No estudo original, seus pesos de Fisher são modestos (' +
                  '; '.join(f'{v}: {F[v][0]:.2f} no conjunto e {F[v][2]:.1f} entre Barolo e Barbera' for v in known) +
                  '), e ')
        else:
            s += 'No estudo original, essas variáveis não estão entre as discriminantes, e '
        s += ('nenhum dos trabalhos enológicos citados as relaciona com as três cultivares; para elas, a interpretação '
              'fica restrita aos dados.')
        out.append(s)
    return out


# ---------------------------------------------------------------------------
# Document
# ---------------------------------------------------------------------------

def build(source, out_path):
    global FIG_DIR
    FIG_DIR = Path(out_path).resolve().parent / FIG_SUBDIR
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    S = {}
    lines = Path(source).read_text(encoding='utf-8').splitlines(keepends=True)
    preamble = section_between(lines, '\\documentclass', '\\begin{document}')
    theory = section_between(lines, '\\section{Introdução}', '\\section{Protocolo experimental}')
    bib = section_between(lines, '\\begin{thebibliography}', '\\end{document}')

    syn = load_synthetic()
    syn_tables = synthetic_section(syn, S)
    syn_cmp = synthetic_comparison(syn, S)
    syn_tp, syn_within = synthetic_tradeoff(syn, S)
    has_real = any((REAL_DIR / m).glob('id[0-9][0-9][0-9].txt') for m in MAIN if (REAL_DIR / m).exists())
    R, appendix = ({}, '')
    if has_real:
        rdf, conds = load_real()
        R = real_section(rdf, conds, S)
        R['case_tabs'], R['case_text'] = case_study(rdf, conds, S)
        R['interp_tabs'], R['interp_text'] = interpretation_study(rdf, conds, S)
        appendix = ''

    reps = S['reps']
    comp = ', '.join(NAMES[c] for c in COMPETITORS)
    excl = ', '.join(EXCLUDED_REAL.values())
    abstract = (
        '\\begin{abstract}\nO Multivariate Fuzzy C-Means (MFCM) atribui pertinências a combinações de grupos e variáveis, '
        'mas o custo reduzido pode se anular quando apenas uma coordenada coincide com o protótipo. Propõe-se o '
        'Regularized Multivariate Fuzzy C-Means (RMFCM), que combina a pertinência multivariada e a pertinência agregada '
        'em um critério de dissimilaridades euclidianas por variável, e sua variante automática Auto-RMFCM, cuja '
        'regularização é calibrada pela heterogeneidade das dispersões marginais. São deduzidas atualizações analíticas, '
        'propriedades de normalização, casos-limite, não degenerescência e convergência dos valores do critério. Os '
        'índices de interpretação da partição e dos grupos baseados em somas de quadrados, já adaptados ao MFCM, são '
        'estendidos aos dois métodos, com decomposição exata da soma de quadrados por grupo e variável, e ilustrados em '
        'uma base real. A '
        f'avaliação compara RMFCM e Auto-RMFCM com sete concorrentes ({comp}) em quatro cenários gaussianos de Monte Carlo '
        f'({reps} réplicas) e em {S.get("found", 0)} bases reais da UCI sob nove condições de pré-processamento. Nos '
        'cenários favoráveis, o Auto-RMFCM apresenta ARI médio próximo ao do RMFCM com a referência fixa comum, sem busca '
        'de hiperparâmetro; nos controles, distâncias adaptativas convencionais são superiores. A avaliação também '
        'evidencia sensibilidade a unidades de medida e à dimensionalidade, e mostra que a calibração deve ignorar variáveis '
        'com MAD nulo, que antes reduziam o Auto-RMFCM ao MFCM. Os resultados reais são analisados separadamente em cada '
        'condição de pré-processamento. A contribuição é delimitada a uma '
        'hipótese de adequação, não a uma superioridade universal.\n\\end{abstract}\n'
        '\\noindent\\textbf{Palavras-chave:} agrupamento fuzzy; pertinências multivariadas; regularização; '
        'heterogeneidade; Rand difuso.\n\n')

    protocol = f"""\\section{{Protocolo experimental}}
\\label{{sec:experiments}}

O estudo investiga quatro questões: (i) em quais configurações de dispersão o RMFCM melhora o agrupamento em relação ao MFCM e a distâncias adaptativas; (ii) em quais configurações os métodos propostos perdem; (iii) em que medida a calibração geométrica se aproxima de uma referência fixa comum de $\\lambda$; e (iv) qual é o custo dessa calibração comparado à busca por valores fixos. RMFCM e Auto-RMFCM são avaliados como métodos distintos em todas as tabelas: o RMFCM usa a referência fixa $\\lambda=10^{{-3}}$, e o Auto-RMFCM calcula $\\lambda$ por~\\eqref{{eq:auto-lambda}}. Ambos são executados pelo mesmo protocolo e pelos mesmos programas que os concorrentes. Os cenários sintéticos foram construídos exploratoriamente para ilustrar mecanismos de sucesso e de falha, e não constituem uma amostra aleatória de todos os possíveis problemas de agrupamento.

\\subsection{{Métodos de comparação}}
Os sete concorrentes são os do repositório de experimentos, executados com $m=2$:
\\begin{{itemize}}
\\item FCM: Fuzzy C-Means euclidiano~\\cite{{bezdek1981}};
\\item FCM-S: FCM com distância quadrática adaptativa global, com um peso por variável e produto unitário~\\cite{{decarvalho2006}};
\\item FCM-D: FCM com distância quadrática adaptativa por grupo e variável~\\cite{{decarvalho2006}};
\\item GK: Gustafson--Kessel, com matriz de covariância fuzzy normalizada pelo determinante~\\cite{{gk1978}};
\\item MFCM: Multivariate Fuzzy C-Means~\\cite{{pimentel2013}};
\\item FCM-MFCM: algoritmo híbrido com pertinências globais e locais, com $\\eta=0.5$~\\cite{{fcmmfcm2022}};
\\item FCM-WD: FCM com pertinência e distância ponderadas~\\cite{{fcmwd2022}}.
\\end{{itemize}}
Os concorrentes mantêm os critérios de parada e as estabilizações numéricas de suas implementações. O RMFCM e o Auto-RMFCM seguem os Algoritmos~\\ref{{alg:rmfcm}} e~\\ref{{alg:auto}}, com tolerância relativa $10^{{-6}}$, limite de 300 atualizações e o tratamento exato de dissimilaridades nulas. A implementação segue a do MFCM do repositório: as pertinências são armazenadas como um tensor $p\\times n\\times c$ e as somas comuns de~\\eqref{{eq:rmfcm-u}} são calculadas uma vez por par indivíduo--grupo, em $O(ncp)$ por iteração. No Auto-RMFCM, $\\lambda$ é calculado uma vez por base e condição, antes de todas as inicializações. Os valores da grade de sensibilidade são executados como métodos separados, RMFCM com cada $\\lambda$ fixo.

\\subsection{{Configuração das execuções e seleção das partições}}
Para cada base, todos os métodos utilizam o número de grupos $c$ igual ao número de classes e $m=2$. Os protótipos iniciais são indivíduos amostrados sem reposição, e todos os métodos recebem as mesmas inicializações: cada execução de um método parte da semente 42. Não se utilizam rótulos para inicializar protótipos, estimar $\\lambda$ automático ou escolher reinicializações. Para cada método, a partição selecionada é
\\begin{{equation}}
 r^*=\\operatorname*{{arg\\,min}}_{{1\\leq r\\leq R}}J^{{(r)}},
\\end{{equation}}
e as métricas externas são calculadas somente sobre ela.

Nos sintéticos, cada cenário tem $B={reps}$ réplicas de Monte Carlo, cada uma com uma nova amostra e $R=100$ inicializações. As amostras são geradas por um fluxo próprio do gerador aleatório, restaurado antes de cada réplica, de modo que todos os métodos, inclusive o GK, cuja inicialização das pertinências também usa o gerador, recebem as mesmas $B$ amostras; as comparações são, por isso, pareadas pela réplica. Os IC bilaterais de 95\\% usam a distribuição $t$ de Student entre as réplicas. Nas bases reais, utilizam-se $R=200$ inicializações por base e condição; elas são buscas de otimização, não réplicas amostrais, e por isso não se calculam IC entre elas.

A grade sintética de sensibilidade é $\\Lambda_s=\\{{{', '.join(f'{l:g}' for l in GRID_SYN)}\\}}$ e a grade real é $\\Lambda_r=\\{{{', '.join(f'{l:g}' for l in GRID_REAL)}\\}}$. A configuração $\\lambda=10^{{-3}}$ é a referência fixa comum a todos os cenários e bases; a grade é apresentada exclusivamente como análise de sensibilidade e custo, e não se seleciona um valor diferente por cenário ou base. Não se comparam valores de $J$ entre fatores de regularização diferentes.

\\subsection{{Métricas de avaliação}}
Para os métodos multivariados, a pertinência ao grupo usada nas métricas é $z_{{ik}}=\\sum_j u_{{ijk}}$; para os demais, a pertinência convencional. A partição rígida é $\\hat{{y}}_k=\\operatorname*{{arg\\,max}}_i z_{{ik}}$. Calculam-se o ARI~\\cite{{hubert1985}}, a NMI com normalização aritmética e o Rand difuso (FR) do repositório, que compara as relações de equivalência fuzzy dos pares de indivíduos,
\\begin{{equation}}
FR=1-\\frac{{2}}{{n(n-1)}}\\sum_{{k<l}}\\left|E_{{kl}}(Z)-E_{{kl}}(Y)\\right|,\\qquad E_{{kl}}(Z)=1-\\frac{{1}}{{c}}\\lVert\\mathbf{{z}}_k-\\mathbf{{z}}_l\\rVert_2^2,
\\end{{equation}}
em que $E_{{kl}}(Y)$ é obtido da partição de referência na mesma forma. O FR utiliza todas as pertinências agregadas, sem defuzzificação, e não é ajustado pelo acaso.

Além do FR, utilizam-se três métricas difusas. O ARI difuso (FARI) e o Jaccard difuso (FJ) seguem Anderson et al.~\\cite{{anderson2010}}: a tabela de contingência difusa $N=Z^\\top R$, com $R\\in\\{{0,1\\}}^{{n\\times K}}$ a matriz das classes, fornece as contagens de pares $a=\\frac12(\\sum_{{ij}}N_{{ij}}^2-n)$, $b=\\frac12(\\sum_i N_{{i\\cdot}}^2-\\sum_{{ij}}N_{{ij}}^2)$, $c=\\frac12(\\sum_j N_{{\\cdot j}}^2-\\sum_{{ij}}N_{{ij}}^2)$ e $d=\\binom{{n}}{{2}}-a-b-c$, com as quais
\\begin{{equation}}
FARI=\\frac{{a-\\frac{{(a+b)(a+c)}}{{a+b+c+d}}}}{{\\frac12[(a+b)+(a+c)]-\\frac{{(a+b)(a+c)}}{{a+b+c+d}}}},\\qquad FJ=\\frac{{a}}{{a+b+c}}.
\\end{{equation}}
Ambos coincidem com o ARI e o Jaccard usuais quando $Z$ é rígida e, ao contrário do FR, são definidos mesmo quando o número de classes difere de $c$. A silhueta difusa (FS) de Campello e Hruschka~\\cite{{campello2006}} pondera a silhueta $s_k$ de cada indivíduo pela diferença entre suas duas maiores pertinências,
\\begin{{equation}}
FS=\\frac{{\\sum_k (z_{{(1)k}}-z_{{(2)k}})\\,s_k}}{{\\sum_k (z_{{(1)k}}-z_{{(2)k}})}};
\\end{{equation}}
é um índice interno, calculado no espaço em que o agrupamento foi feito, sem usar rótulos.

Nos sintéticos, os centros populacionais são conhecidos e utiliza-se o erro de recuperação dos protótipos
\\begin{{equation}}
E_V=\\min_{{\\pi\\in\\mathfrak{{S}}_c}}\\sum_{{i=1}}^c\\lVert\\boldsymbol{{\\mu}}_i-\\mathbf{{v}}_{{\\pi(i)}}\\rVert_2,
\\end{{equation}}
com os protótipos induzidos pelas pertinências agregadas, $\\mathbf{{v}}_i=\\sum_k z_{{ik}}^m\\mathbf{{x}}_k/\\sum_k z_{{ik}}^m$, a mesma definição para todos os métodos. Para FCM, FCM-S, FCM-D e GK, ela coincide com os protótipos do próprio método; para os métodos multivariados e para o FCM-WD, é uma aproximação comum.

Para os dois propostos, calculam-se ainda os índices de interpretação da Seção~\\ref{{sec:interpretacao}} sobre a partição selecionada (Seção~\\ref{{sec:interp-real}}). Eles descrevem a partição de cada método e não entram nas comparações entre métodos.

\\subsection{{Tempo de execução}}
O tempo de CPU corresponde à execução de todas as inicializações de um método e à seleção da de menor critério; no Auto-RMFCM, inclui o cálculo de $\\lambda$. Cada método é executado em um processo próprio, com uma única thread de BLAS. A busca sequencial tem custo
\\begin{{equation}}
T_{{\\mathrm{{grade}}}}=\\sum_{{\\lambda\\in\\Lambda}} T_{{RMFCM}}(\\lambda),\\qquad
S=\\frac{{T_{{\\mathrm{{grade}}}}}}{{T_{{Auto-RMFCM}}}}.
\\end{{equation}}

A relação entre o tempo de processamento e o desempenho é analisada separadamente para cada métrica, em cada cenário sintético e em cada condição real. Entre os métodos, cada um é representado pelo par (tempo, desempenho): nos sintéticos, o tempo médio por réplica e a média da métrica; nos reais, a média geométrica do tempo entre as bases, que varia em ordens de grandeza entre elas, e o posto médio da métrica na condição. Um método pertence à fronteira de Pareto quando nenhum outro é, ao mesmo tempo, não mais lento e não pior, sendo estritamente melhor em pelo menos um dos dois; a correlação de Spearman entre tempo e desempenho dos nove métodos indica se os métodos mais caros tendem a ser os melhores. Nos sintéticos, calcula-se também, para cada método, a correlação ao longo das réplicas entre o tempo e a métrica, com correção de Holm.

"""
    params = """\\begin{table}[htbp]
\\centering
\\small
\\caption{Parâmetros populacionais. Variâncias apresentadas na ordem das variáveis $X$ e $Y$; $h_i$ é a razão entre maior e menor variância intragrupo.}
\\label{tab:synthetic-cfg}
\\begin{tabular}{lrrrrrrr}
\\toprule
Cenário & Id & $n_1/n_2$ & $\\mu_2$ & $\\mathrm{diag}(\\Sigma_1)$ & $\\mathrm{diag}(\\Sigma_2)$ & $h_1$ & $h_2$ \\\\
\\midrule
S1 & 47 & 182/18 & (8.5; 1.2) & (20; 0.05) & (7; 0.2) & 400.0 & 35.0 \\\\
S2 & 48 & 180/20 & (10; 2) & (40; 0.1) & (8; 0.4) & 400.0 & 20.0 \\\\
S3 & 49 & 100/100 & (0; 3) & (20; 0.5) & (20; 0.5) & 40.0 & 40.0 \\\\
S4 & 50 & 180/20 & (12; 3.5) & (20; 0.5) & (30; 1) & 40.0 & 30.0 \\\\
\\bottomrule
\\end{tabular}
\\end{table}
"""
    synthetic = f"""\\section{{Experimentos com dados sintéticos}}
\\label{{sec:synthetic}}
Cada cenário contém dois grupos gaussianos bivariados de tamanhos fixos, com matriz de covariância diagonal (ids 47 a 50 de \\texttt{{datasets\\_synthetic.py}}). As amostras são geradas sem contaminação, variáveis irrelevantes artificiais ou rotação. Não se aplica padronização, pois o objetivo é investigar explicitamente a heterogeneidade entre as escalas das variáveis.

\\subsection{{Configurações populacionais e hipótese de adequação}}
Os cenários S1 e S2 apresentam forte desbalanceamento, uma variável com variância muito maior que a outra e inversão da ordenação das dispersões entre grupos. Os controles S3 e S4 não foram escolhidos para favorecer a proposta: S3 tem grupos balanceados, covariâncias idênticas e separação somente na variável de menor variância; S4 mantém desbalanceamento, mas possui heterogeneidade menos extrema e dispersões crescentes em ambas as variáveis no segundo grupo. O centro do primeiro grupo é sempre $(0,0)$.

{params}
{scatter_figure()}
\\clearpage
\\subsection{{Qualidade de agrupamento, protótipos e sensibilidade a $\\lambda$}}
As Tabelas~\\ref{{tab:s-ARI}}--\\ref{{tab:s-FSilhouette}} apresentam todos os métodos e todos os valores da grade. A linha RMFCM ($\\lambda=0.001$) é o método RMFCM; a última linha é o Auto-RMFCM, e o valor entre parênteses na tabela de ARI é a média de $\\lambda$ automático entre as réplicas. Negrito compara somente os sete concorrentes, o RMFCM e o Auto-RMFCM: o de melhor média e os que não diferem dele pelo Wilcoxon signed-rank pareado com Holm.

{syn_tables}
\\subsection{{Comparação pareada e custo computacional}}
A Tabela~\\ref{{tab:paired}} compara o Auto-RMFCM com o concorrente de maior ARI médio (identificado a posteriori, apenas para descrição) e com o RMFCM. Como todas as réplicas são as mesmas para todos os métodos, as comparações seguem o protocolo dos dados reais, com as réplicas como blocos: diagramas de diferença crítica (Figuras~\\ref{{fig:cd-S1}}--\\ref{{fig:cd-S4}}), Wilcoxon signed-rank com Holm, vitórias/empates/derrotas com o teste dos sinais e o teste bayesiano signed-rank, resumidos na Tabela~\\ref{{tab:s-summary}} e detalhados no Apêndice (Tabela~\\ref{{tab:s-pairwise}}). O teste de Wilcoxon avalia diferenças, não prova equivalência; a equivalência prática é avaliada pelo teste bayesiano.

{syn_cmp}
{synthetic_text(S)}
\\clearpage
\\subsection{{Tempo de processamento e desempenho}}
\\label{{sec:syn-time}}
{synthetic_tradeoff_text(S)}

{syn_tp}
\\clearpage
"""
    real = ''
    if has_real:
        inc = ''
        if S['inc_fr']:
            inc += (f' Em {", ".join(S["inc_fr"])}, o número de classes da referência difere do $c$ do registro, '
                    'de modo que o FR não é definido em nenhuma execução; essas bases ficam fora das tabelas por base '
                    'e dos testes.')
        if S['inc_fail']:
            inc += (f' Também ficam de fora as bases em que algum método não produziu solução válida: '
                    f'{"; ".join(S["inc_fail"])}, em que nenhuma das 200 inicializações gerou $J$ finito.')
        if not S['incomplete']:
            inc = ' Todas as bases têm resultados completos.'
        real = f"""\\section{{Experimentos em dados reais da UCI}}
\\label{{sec:real}}
\\subsection{{Bases e pré-processamento}}
Utilizam-se as bases do registro \\texttt{{datasets\\_real.py}}, obtidas do repositório UCI~\\cite{{uci}}, exceto {excl}, de maior custo computacional, excluídas pelo tempo de execução e não pelo desempenho dos métodos. Cada base é usada integralmente. As variáveis contínuas têm colunas constantes removidas; as categóricas são codificadas em 0/1 (binárias) ou one-hot (nominais). As nove condições de pré-processamento são as do estudo real do repositório (Tabela~\\ref{{tab:conds}}): transformação padronizada ou Yeo--Johnson das variáveis contínuas, seguida de PCA com duas ou cinco componentes, sem ou com branqueamento (P1--P8), e a padronização z-score de todas as variáveis, sem PCA (P9). A transformação e a PCA não usam rótulos. Classes do benchmark são aproximações de estruturas de agrupamento, não necessariamente componentes geométricos naturais.{inc}

{R['conds']}
{R['data']}
\\subsection{{Organização da análise}}
As condições de pré-processamento alteram o espaço em que o agrupamento é feito e, portanto, o próprio problema. Por isso, nenhuma análise desta seção agrega resultados de condições diferentes: postos, testes e contagens são calculados dentro de cada condição, com as bases como blocos. A análise principal usa as {len(S['cont_names'])} bases completas sem variáveis categóricas no registro ({', '.join(S['cont_names'])}), nas quais nenhuma coluna é codificada em 0/1 ou one-hot; algumas variáveis desse recorte são numéricas discretas no repositório (por exemplo, contagens e escalas ordinais) e foram mantidas como estão. A mesma análise sobre todas as {S['complete']} bases completas, incluindo as {S['n_cat']} com variáveis categóricas, está no Apêndice~\\ref{{app:real-all}}.

Em cada condição, seguindo Dem\\v{{s}}ar~\\cite{{demsar2006}}, aplica-se o teste de Friedman aos nove métodos principais (sete concorrentes, RMFCM e Auto-RMFCM) em cada métrica, com correção de Holm nas seis métricas da condição, e apresentam-se os diagramas de diferença crítica de Nemenyi. Como o pós-teste baseado em postos médios depende do conjunto de métodos comparados~\\cite{{benavoli2016}}, as conclusões par a par usam a contagem de vitórias, empates e derrotas com o teste dos sinais e o teste de Wilcoxon pareado, ambos com correção de Holm dentro da condição, e o teste bayesiano signed-rank~\\cite{{benavoli2017}}, cujas tabelas estão no Apêndice~\\ref{{app:real-bayes}}. Os valores por base, condição e métrica estão no Apêndice~\\ref{{app:real}}.

{R['summary']}
\\clearpage
\\subsection{{Resultados por condição}}
{''.join(R['main'])}
\\subsection{{Calibração, custo e associação exploratória}}
A Tabela~\\ref{{tab:r-lambda}} registra $\\lambda_A$ por base e condição, e a Tabela~\\ref{{tab:r-lamsum}} compara, em cada condição, o Auto-RMFCM com o RMFCM de referência e com o melhor valor da grade. A Tabela~\\ref{{tab:r-times}} apresenta o custo por condição e a Tabela~\\ref{{tab:assoc}} relaciona, em caráter exploratório, a diferença de ARI a descritores disponíveis sem rótulos.

{R['lambda']}
{R['lam_sum']}
{R['times']}
{R['assoc']}
\\clearpage
\\subsection{{Tempo de processamento e desempenho}}
\\label{{sec:real-time}}
{real_tradeoff_text(S, conds)}

{R['tp_speed']}
{R['tp_table']}
{''.join(R['tp_figs'])}
\\clearpage
\\subsection{{Estudos de caso na condição {S['case']['P']}: coerência com os sintéticos}}
\\label{{sec:cases}}
Para verificar se as conclusões dos sintéticos se mantêm em dados reais, escolhem-se, na condição {S['case']['P']}, as duas bases sem variáveis categóricas em que o melhor dos dois propostos mais supera o melhor dos sete concorrentes em {CASE_METRIC} e as duas em que mais fica abaixo dele. As métricas comuns aos dois experimentos (ARI, NMI, FR, FARI, FJ e FS; o $E_V$ só existe nos sintéticos) são lidas cada uma separadamente, sem combinação entre métricas nem entre bases. Em seguida, calculam-se para essas bases e para os cenários S1--S4 as mesmas estatísticas dos dados (classes, dispersão por grupo e variável, separação por variável, correlação, forma das marginais, empates, escala da regularização e a regra de decisão de cada geometria com os centros verdadeiros), cada uma ligada a uma parte da formulação dos propostos (Tabelas~\\ref{{tab:case-map}} e~\\ref{{tab:case-stats}}).

{R['case_tabs']}
{R['case_text']}

\\clearpage
\\subsection{{Interpretação da partição e dos grupos na condição {S['case']['P']}}}
\\label{{sec:interp-real}}
{R['interp_text']}

{R['interp_tabs']}
\\clearpage
\\subsection{{Discussão dos resultados reais}}
{real_text(S, conds)}
\\clearpage
"""
    discussion = """\\section{Discussão e ameaças à validade}
A contribuição do RMFCM é a ligação explícita entre a pertinência por variável e a pertinência agregada. A regularização corrige a dissimilaridade nula causada por coincidência em uma única coordenada quando $\\lambda>0$, preserva a proporcionalidade intragrupo do MFCM para protótipos fixos e não introduz métricas aprendidas. A propriedade $p^{-m}$ explica a escala reduzida da regularização, mas não implica que a razão de dispersões marginais seja um estimador consistente do melhor $\\lambda$. A versão automática oferece uma parametrização determinística, não uma minimização conjunta do critério de agrupamento.

As principais ameaças à validade são: a seleção exploratória dos cenários sintéticos, com dois grupos e duas dimensões; a sensibilidade a unidades; a restrição da calibração às variáveis de MAD positivo, introduzida depois de observado o colapso da regra anterior nos mesmos dados reais e, portanto, sem validação independente; a redução por PCA a duas ou cinco componentes em oito das nove condições reais, que altera a heterogeneidade marginal usada pela calibração; a exclusão das seis bases de maior custo; nos estudos de caso, a escolha de quatro bases pelos extremos do desempenho e descritores calculados com os rótulos, apenas descritivos; os critérios de parada distintos entre as implementações concorrentes e as propostas; a definição comum de protótipos induzidos para $E_V$; e a comparação com um conjunto limitado de concorrentes. O benchmark fixa $m=2$ e conhece $c$. Os tempos dependem da implementação, da tolerância e da grade de busca.

\\section{Conclusão}
Os resultados sustentam que, em estruturas de forte heterogeneidade e inversão de dispersões entre grupos, o RMFCM regularizado pode melhorar a recuperação dos grupos e dos protótipos em relação ao MFCM e ao FCM adaptativo. O Auto-RMFCM pode aproximar-se do desempenho do RMFCM com a referência fixa nessas condições, evitando a busca completa. Quando uma métrica global ou por grupo descreve adequadamente as dispersões, os concorrentes adaptativos podem ser mais adequados. Em dados reais, o desempenho depende da condição de pré-processamento: sem PCA, a calibração restrita às variáveis de MAD positivo deixa de reduzir o Auto-RMFCM ao MFCM, mas a regra marginal não garante desempenho semelhante à referência fixa em todas as bases, e com PCA os concorrentes adaptativos tendem a ser superiores. Quanto ao custo, o tempo de processamento não determina o desempenho em nenhuma métrica: o Auto-RMFCM tem custo próximo ao dos métodos mais rápidos, fica na fronteira de Pareto tempo--desempenho nos cenários favoráveis e evita a busca na grade de $\\lambda$, mas nos controles e em parte das condições reais os concorrentes adaptativos são melhores com custo apenas algumas vezes maior. A recomendação é condicional: considerar o RMFCM em estruturas de dispersão muito distintas, avaliando a escala, a dimensionalidade e a adequação de distâncias adaptativas, sem adotar a calibração automática como regra universal.

"""
    app = ('\\appendix\n\\section{Comparações par a par nos sintéticos}\n\\label{app:syn}\n' + S['syn_app'] + '\n'
           + syn_within + '\n')
    if has_real:
        app += ('\\section{Valores por base, condição e métrica em dados reais}\n\\label{app:real}\nAs tabelas '
                'registram o valor de cada método em cada base, separadamente por condição e métrica, e a grade fixa de '
                '$\\lambda$ em cada condição. As linhas de média e posto médio usam somente as bases sem variáveis '
                'categóricas da condição. Os valores completos estão em \\texttt{results\\_real/<MÉTODO>/idXXX.txt}.\n\n'
                + R['app_values'] + '\n' + R['app_grid'] + '\n\\clearpage\n'
                '\\section{Teste bayesiano por condição}\n\\label{app:real-bayes}\nBases sem variáveis categóricas.\n\n'
                + '\n'.join(R['app_bayes']) + '\n\\clearpage\n'
                '\\section{Análise por condição com todas as bases completas}\n\\label{app:real-all}\nRepete a análise '
                'da Seção~\\ref{sec:real} sobre todas as bases completas, incluindo as que têm variáveis categóricas '
                'codificadas em 0/1 ou one-hot.\n\n' + '\n'.join(R['app_all']) + '\n')
    repro = """\\section{Reprodutibilidade}
Os sintéticos são executados com \\texttt{experiment\\_synthetic\\_parallel.py} (um processo por método e cenário, \\texttt{--dataset 47} a \\texttt{50}, \\texttt{--mc 100 --nrep 100}) e gravados em \\texttt{results/<id>/<método>.txt}; os reais, com \\texttt{experiment\\_real\\_datasets\\_parallel.py} (\\texttt{--nrep 200}, nove condições) e gravados em \\texttt{results\\_real/<MÉTODO>/}. Os métodos RMFCM, Auto\\_RMFCM e RMFCM\\_$\\langle\\lambda\\rangle$ estão registrados em \\texttt{methods/registry.py}. Os índices de interpretação são calculados por \\texttt{interpretation\\_indices} (\\texttt{methods/RMFCM.py}) ao final de cada execução e, para as partições selecionadas na condição P9, por \\texttt{interpretation\\_real.py}, que os grava em \\texttt{results\\_real/interpretation/<MÉTODO>\\_P9.json}. Este documento é gerado por \\texttt{build\\_rmfcm\\_tex.py}. A semente é 42 no início de cada execução. Os resultados podem variar em últimos dígitos e nos tempos em outras plataformas.

"""
    # The extra references are inserted only once (the source may be a previous output).
    if '\\bibitem{decarvalho2006}' not in bib:
      bib = bib.replace('\\bibitem{demsar2006}',
                      '\\bibitem{decarvalho2006} F. A. T. de Carvalho, C. P. Tenório e N. L. Cavalcanti Junior. Partitional '
                      'fuzzy clustering methods based on adaptive quadratic distances. \\textit{Fuzzy Sets and Systems}, '
                      '157, 2833--2857, 2006. \\url{https://doi.org/10.1016/j.fss.2006.06.004}.\n'
                      '\\bibitem{fcmmfcm2022} A hybrid algorithm for fuzzy clustering based on global and local membership '
                      'degree. IEEE, 2022. \\url{https://ieeexplore.ieee.org/abstract/document/9892394}.\n'
                      '\\bibitem{fcmwd2022} Fuzzy C-means clustering algorithms with weighted membership and distance. '
                      '\\textit{International Journal of Uncertainty, Fuzziness and Knowledge-Based Systems}, 2022. '
                      '\\url{https://doi.org/10.1142/S0218488522500143}.\n'
                      '\\bibitem{anderson2010} D. T. Anderson, J. C. Bezdek, M. Popescu e J. M. Keller. Comparing fuzzy, '
                      'probabilistic, and possibilistic partitions. \\textit{IEEE Transactions on Fuzzy Systems}, 18(5), '
                      '906--918, 2010.\n'
                      '\\bibitem{campello2006} R. J. G. B. Campello e E. R. Hruschka. A fuzzy extension of the silhouette '
                      'width criterion for cluster analysis. \\textit{Fuzzy Sets and Systems}, 157(21), 2858--2875, 2006.\n'
                      '\\bibitem{benavoli2016} A. Benavoli, G. Corani e F. Mangili. Should we really use post-hoc tests '
                      'based on mean-ranks? \\textit{Journal of Machine Learning Research}, 17(5), 1--10, 2016.\n'
                      '\\bibitem{benavoli2017} A. Benavoli, G. Corani, J. Dem\\v{s}ar e M. Zaffalon. Time for a change: '
                      'a tutorial for comparing multiple classifiers through Bayesian analysis. \\textit{Journal of '
                      'Machine Learning Research}, 18(77), 1--36, 2017.\n\\bibitem{demsar2006}')
    if '\\bibitem{forina1986}' not in bib:
        bib = bib.replace('\\bibitem{uci}', WINE_BIB + '\\bibitem{uci}')
    doc = (preamble + '\\begin{document}\n\\maketitle\n' + abstract + theory + protocol + synthetic + real +
           discussion + app + repro + bib + '\\end{document}\n')
    Path(out_path).write_text(doc, encoding='utf-8')
    print(f'Written {out_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--out', default=str(SCRIPT_DIR / 'RMFCM_Auto_RMFCM_novos_experimentos.tex'))
    args = parser.parse_args()
    build(args.source, args.out)
