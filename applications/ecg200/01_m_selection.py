"""Third-order rule (Section 5.2.5 of the paper): mean objective over 30 bootstrap resamples for each m of the grid."""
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
fn = os.path.join(RESULTS, 'm_selection_runs.json'); res = json.load(open(fn)) if os.path.exists(fn) else {}
for b in range(30):
    for m in GRID:
        k = '%d|%.1f' % (b, m)
        if k in res: continue
        ii = np.random.default_rng(5000 + b).choice(len(P), len(P), replace=True)
        res[k] = float(best_imfcm(P[ii], m, 10)[2])
    json.dump(res, open(fn, 'w'))
Jb = [np.mean([res['%d|%.1f' % (b, m)] for b in range(30)]) for m in GRID]
Dv, sel = derivs(Jb)
json.dump(dict(Jbar=Jb, D=[list(map(float, d)) for d in Dv], sel=sel), open(os.path.join(RESULTS, 'm_selection_summary.json'), 'w'))
print('selected m (first peak of dJ, d2J, d3J):', sel)
