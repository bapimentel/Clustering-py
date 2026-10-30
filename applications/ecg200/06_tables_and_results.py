"""Merged results file (results/resultados_ecg200.json) and LaTeX table of the comparison (latex/table_ecg_comparison.tex)."""
import os, json
from config import RESULTS, LATEX
S1 = json.load(open(os.path.join(RESULTS, 'analysis.json'))); S2 = json.load(open(os.path.join(RESULTS, 'bootstrap_summary.json'))); S3 = json.load(open(os.path.join(RESULTS, 'm_grid.json')))
res = dict(dataset='ECG200 (UCR), 200 heartbeats: 67 myocardial infarction (MI), 133 normal; 96 samples; z-score per sample; PCA with 5 components',
  protocol=dict(c=2, m=2.0, initializations=200, bootstrap=dict(resamples=200, initializations=20, components='fixed'), m_rule=dict(Jbar_bootstrap=30, initializations=10, grid=list(S3['grid'].keys()))),
  pca=dict(explained_variance=S1['pca']['evr'], cumulative=S1['pca']['evr_cum'], corr_sample_PC=S1['pca']['corr'], contribution_pct=S1['pca']['contrib'], cohen_d_per_sample=S1['pca']['d_time'], cohen_d_per_PC=S1['coherence']['d_pc']),
  comparison_m2=S1['comparison'], bootstrap=S2, m_rule=dict(Jbar=S3['Jbar'], d3=S3['D3'], selected=S3['sel'], imfcm_grid=S3['grid']),
  imfcm_interpretation=S1['imfcm'], coherence=S1['coherence'], memberships=S1['memb'], sensitivity_m=S1['sens'],
  note='Clusters ordered as [MI cluster, normal cluster] after Hungarian matching.')
json.dump(res, open(os.path.join(RESULTS, 'resultados_ecg200.json'), 'w'), indent=1)
ms = ['FCM', 'GK', 'FCM-S', 'FCM-D', 'MFCM', 'IMFCM']; cols = ['ARI', 'NMI', 'OA', 'AA', 'kappa', 'Dice', 'MAE', 'FR']; lower = {'MAE'}
best = {c_: (min if c_ in lower else max)(ms, key=lambda m: round(S1['comparison'][m][c_], 3)) for c_ in cols}
L = [r'\begin{tabular}{@{}lcccccccc@{}}', r'\toprule', 'Algorithm & ' + ' & '.join(cols) + r' \\', r'\midrule']
for m in ms:
    cells = []
    for c_ in cols:
        v = '%.3f' % S1['comparison'][m][c_]
        cells.append(r'\textbf{%s}' % v if round(S1['comparison'][m][c_], 3) == round(S1['comparison'][best[c_]][c_], 3) else v)
    L.append(m + ' & ' + ' & '.join(cells) + r' \\')
L += [r'\bottomrule', r'\end{tabular}']
open(os.path.join(LATEX, 'table_ecg_comparison.tex'), 'w').write('\n'.join(L) + '\n')
print('written: results/resultados_ecg200.json, latex/table_ecg_comparison.tex')
