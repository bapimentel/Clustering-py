"""Builds the LaTeX report of the RMFCM / Auto-RMFCM experiments from the standard outputs.

    python build_rmfcm_tex.py --source RMFCM_Auto_RMFCM_novos_experimentos.tex [--out file.tex] [--no-png]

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
variables; appendix: all complete datasets. The same Nemenyi diagrams are also saved as
PNG in results_real/nemenyi/ (nemenyi_sem_categoricas_P<k>.png, nemenyi_todas_P<k>.png).
"""
import argparse
import contextlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import statistical_tests as st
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
    panels = []
    for (met, n, stat, p, ranks, top), a in zip(fr, adj):
        panels.append(f'\\textbf{{{met}}} ($N={n}$, Friedman $\\chi^2_F={stat:.1f}$, $p_{{Holm}}={sci(a).strip("$")}$)\\\\[2pt]\n'
                      + '\\scalebox{0.8}{' + st.cd_tikz(ranks.to_dict(), st.nemenyi_cd(k, n), SHORT) + '}')
    out['cd'] = ('\\begin{figure}[p]\n\\centering\n' + '\n\\par\\medskip\n'.join(panels) +
                 f'\n\\caption{{Diagramas de diferença crítica de Nemenyi na condição {P} ({cond_tt(c)}), {N} bases {desc} '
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
               'por condição: ' + beat + '.')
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
# Document
# ---------------------------------------------------------------------------

def save_cd_png(S, conds, out_dir=None):
    """Nemenyi diagrams of every condition as PNG, one image per condition with the six metrics."""
    from PIL import Image
    out = Path(out_dir) if out_dir else REAL_DIR / 'nemenyi'
    out.mkdir(parents=True, exist_ok=True)
    for key, tag, desc in [('cond', 'sem_categoricas', 'bases sem variáveis categóricas'),
                           ('cond_all', 'todas', 'todas as bases completas')]:
        for c in conds:
            res, P = S[key][c], COND_SHORT[c]
            files = []
            for met, _ in REAL_METRICS:
                ranks = {SHORT[m]: v for m, v in res['rank'][met].items()}
                f = out / f'_{tag}_{P}_{met}.png'
                st.plot_cd(ranks, res['cd'][met], f, f'{P} ({c}) - {met} - N={res["n"][met]} {desc}, '
                                                    f'Friedman p_Holm={res["fried"][met][1]:.3g}')
                files.append(f)
            ims = [Image.open(f) for f in files]
            canvas = Image.new('RGB', (max(i.width for i in ims), sum(i.height for i in ims)), 'white')
            y = 0
            for i in ims:
                canvas.paste(i, (0, y))
                y += i.height
                i.close()
            canvas.save(out / f'nemenyi_{tag}_{P}.png')
            for f in files:
                f.unlink()
    print(f'Nemenyi PNGs in {out}')


def build(source, out_path, png=True):
    S = {}
    lines = Path(source).read_text(encoding='utf-8').splitlines(keepends=True)
    preamble = section_between(lines, '\\documentclass', '\\begin{document}')
    theory = section_between(lines, '\\section{Introdução}', '\\section{Protocolo experimental}')
    bib = section_between(lines, '\\begin{thebibliography}', '\\end{document}')

    syn = load_synthetic()
    syn_tables = synthetic_section(syn, S)
    syn_cmp = synthetic_comparison(syn, S)
    has_real = any((REAL_DIR / m).glob('id[0-9][0-9][0-9].txt') for m in MAIN if (REAL_DIR / m).exists())
    R, appendix = ({}, '')
    if has_real:
        rdf, conds = load_real()
        R = real_section(rdf, conds, S)
        if png:
            save_cd_png(S, conds)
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
        'propriedades de normalização, casos-limite, não degenerescência e convergência dos valores do critério. A '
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

\\subsection{{Tempo de execução}}
O tempo de CPU corresponde à execução de todas as inicializações de um método e à seleção da de menor critério; no Auto-RMFCM, inclui o cálculo de $\\lambda$. Cada método é executado em um processo próprio, com uma única thread de BLAS. A busca sequencial tem custo
\\begin{{equation}}
T_{{\\mathrm{{grade}}}}=\\sum_{{\\lambda\\in\\Lambda}} T_{{RMFCM}}(\\lambda),\\qquad
S=\\frac{{T_{{\\mathrm{{grade}}}}}}{{T_{{Auto-RMFCM}}}}.
\\end{{equation}}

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
\\subsection{{Discussão dos resultados reais}}
{real_text(S, conds)}
\\clearpage
"""
    discussion = """\\section{Discussão e ameaças à validade}
A contribuição do RMFCM é a ligação explícita entre a pertinência por variável e a pertinência agregada. A regularização corrige a dissimilaridade nula causada por coincidência em uma única coordenada quando $\\lambda>0$, preserva a proporcionalidade intragrupo do MFCM para protótipos fixos e não introduz métricas aprendidas. A propriedade $p^{-m}$ explica a escala reduzida da regularização, mas não implica que a razão de dispersões marginais seja um estimador consistente do melhor $\\lambda$. A versão automática oferece uma parametrização determinística, não uma minimização conjunta do critério de agrupamento.

As principais ameaças à validade são: a seleção exploratória dos cenários sintéticos, com dois grupos e duas dimensões; a sensibilidade a unidades; a restrição da calibração às variáveis de MAD positivo, introduzida depois de observado o colapso da regra anterior nos mesmos dados reais e, portanto, sem validação independente; a redução por PCA a duas ou cinco componentes em oito das nove condições reais, que altera a heterogeneidade marginal usada pela calibração; a exclusão das seis bases de maior custo; os critérios de parada distintos entre as implementações concorrentes e as propostas; a definição comum de protótipos induzidos para $E_V$; e a comparação com um conjunto limitado de concorrentes. O benchmark fixa $m=2$ e conhece $c$. Os tempos dependem da implementação, da tolerância e da grade de busca.

\\section{Conclusão}
Os resultados sustentam que, em estruturas de forte heterogeneidade e inversão de dispersões entre grupos, o RMFCM regularizado pode melhorar a recuperação dos grupos e dos protótipos em relação ao MFCM e ao FCM adaptativo. O Auto-RMFCM pode aproximar-se do desempenho do RMFCM com a referência fixa nessas condições, evitando a busca completa. Quando uma métrica global ou por grupo descreve adequadamente as dispersões, os concorrentes adaptativos podem ser mais adequados. Em dados reais, o desempenho depende da condição de pré-processamento: sem PCA, a calibração restrita às variáveis de MAD positivo deixa de reduzir o Auto-RMFCM ao MFCM, mas a regra marginal não garante desempenho semelhante à referência fixa em todas as bases, e com PCA os concorrentes adaptativos tendem a ser superiores. A recomendação é condicional: considerar o RMFCM em estruturas de dispersão muito distintas, avaliando a escala, a dimensionalidade e a adequação de distâncias adaptativas, sem adotar a calibração automática como regra universal.

"""
    app = ('\\appendix\n\\section{Comparações par a par nos sintéticos}\n\\label{app:syn}\n' + S['syn_app'] + '\n')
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
Os sintéticos são executados com \\texttt{experiment\\_synthetic\\_parallel.py} (um processo por método e cenário, \\texttt{--dataset 47} a \\texttt{50}, \\texttt{--mc 100 --nrep 100}) e gravados em \\texttt{results/<id>/<método>.txt}; os reais, com \\texttt{experiment\\_real\\_datasets\\_parallel.py} (\\texttt{--nrep 200}, nove condições) e gravados em \\texttt{results\\_real/<MÉTODO>/}. Os métodos RMFCM, Auto\\_RMFCM e RMFCM\\_$\\langle\\lambda\\rangle$ estão registrados em \\texttt{methods/registry.py}. Este documento é gerado por \\texttt{build\\_rmfcm\\_tex.py}. A semente é 42 no início de cada execução. Os resultados podem variar em últimos dígitos e nos tempos em outras plataformas.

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
    doc = (preamble + '\\begin{document}\n\\maketitle\n' + abstract + theory + protocol + synthetic + real +
           discussion + app + repro + bib + '\\end{document}\n')
    Path(out_path).write_text(doc, encoding='utf-8')
    print(f'Written {out_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--out', default=str(SCRIPT_DIR / 'RMFCM_Auto_RMFCM_novos_experimentos.tex'))
    parser.add_argument('--no-png', action='store_true', help='Do not write the Nemenyi PNGs of the real data.')
    args = parser.parse_args()
    build(args.source, args.out, png=not args.no_png)
