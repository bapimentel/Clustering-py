"""200 bootstrap resamples (fixed principal components, 20 initializations): comparison of the algorithms and stability of the IMFCM interpretation."""
import os, json, numpy as np
from scipy.stats import spearmanr, mannwhitneyu
from sklearn.metrics import adjusted_rand_score as ari
import algorithms as algs
from metrics import ext_metrics, all_metrics, match
from ecg_data import load_ecg
from core import GRID, F, bestf, best_imfcm, derivs, indices, order_of, C as c
from config import RESULTS
X, y, P, mu, sd, Vt, s = load_ecg(); n, p = P.shape; M = 2.0; R = 200
lam = s**2 / n; evr = s**2 / (s**2).sum()
fn = os.path.join(RESULTS, 'bootstrap_runs.json'); res = json.load(open(fn)) if os.path.exists(fn) else []
b0 = bestf(algs.imfcm, P); p0 = b0[0].argmax(1); o0 = order_of(p0, y)
G = {k: F[k] for k in ['FCM', 'GK', 'FCM-S', 'FCM-D', 'IMFCM']}
for b in range(len(res), 200):
    ii = np.random.default_rng(9000 + b).choice(n, n, replace=True); Pb = P[ii]; yb = y[ii]; row = {}
    for k, f in G.items():
        bb = bestf(f, Pb, R=20, seed=b); row[k] = all_metrics(yb, bb[0], [0, 1])
        if k == 'IMFCM':
            pb = bb[0].argmax(1); o = order_of(pb, yb); I = indices(Pb, bb[3][0], bb[3][1]); A = bb[3][1][o]; Cc = (I['B'] / I['B'].sum(1, keepdims=True))[o]
            uniq = np.unique(ii); first = {v: np.flatnonzero(ii == v)[0] for v in uniq}; pbu = np.array([pb[first[v]] for v in uniq]); p0u = p0[uniq]
            jac = [len(set(uniq[p0u == o0[i]]) & set(uniq[pbu == o[i]])) / max(len(set(uniq[p0u == o0[i]]) | set(uniq[pbu == o[i]])), 1) for i in range(2)]
            row['_imfcm'] = dict(A=A.tolist(), CTR=Cc.tolist(), jac=jac, ari_orig=float(ari(p0u, pbu)))
    res.append(row)
    if b % 20 == 19: json.dump(res, open(fn, 'w'))
json.dump(res, open(fn, 'w'))
ms = ['FCM', 'GK', 'FCM-S', 'FCM-D', 'IMFCM']; out = {'comparison': {}}
for met in ['ARI', 'NMI', 'OA', 'AA', 'kappa', 'Dice', 'MAE']:
    sg = -1 if met == 'MAE' else 1; V = {m: np.array([r[m][met] for r in res]) for m in ms}
    best = np.array([max(ms, key=lambda m: sg * r[m][met]) for r in res]); d = {}
    for m in ['FCM', 'GK', 'FCM-S', 'FCM-D']:
        dd = sg * (V['IMFCM'] - V[m]); d[m] = [float(dd.mean()), *map(float, np.percentile(dd, [2.5, 97.5]))]
    out['comparison'][met] = dict(best_share=float((best == 'IMFCM').mean()), diff=d)
I = [r['_imfcm'] for r in res]; A = np.array([x['A'] for x in I]); Cc = np.array([x['CTR'] for x in I])
out['A_ci'] = np.percentile(A, [2.5, 97.5], axis=0).tolist(); out['CTR_ci'] = np.percentile(Cc, [2.5, 97.5], axis=0).tolist()
out['topCTR_PC1'] = [float((Cc[:, i].argmax(1) == 0).mean()) for i in range(2)]
mins = [A[:, i].argmin(1) for i in range(2)]; out['minA_mode'] = [int(np.bincount(m_, minlength=5).argmax()) for m_ in mins]
out['minA_freq'] = [float((m_ == np.bincount(m_, minlength=5).argmax()).mean()) for m_ in mins]
J = np.array([x['jac'] for x in I]); out['jac_mean'] = J.mean(0).tolist(); a = np.array([x['ari_orig'] for x in I])
out['ari_orig_median'] = float(np.median(a)); out['ari_orig_iqr'] = np.percentile(a, [25, 75]).tolist()
json.dump(out, open(os.path.join(RESULTS, 'bootstrap_summary.json'), 'w'))
for met, v in out['comparison'].items(): print('%-6s IMFCM best in %.0f%% of resamples' % (met, 100 * v['best_share']), v['diff'])
