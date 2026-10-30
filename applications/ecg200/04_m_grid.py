"""ARI, largest weight and median largest membership of IMFCM over the grid of m (50 initializations)."""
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
out = {}
for m in GRID:
    b = bestf(algs.imfcm, P, m=m, R=50); pr = b[0].argmax(1)
    out['%.1f' % m] = dict(ARI=float(ari(y, pr)), maxA=float(b[3][1].max()), med_maxU=float(np.median(b[0].max(1))))
A_ = json.load(open(os.path.join(RESULTS, 'm_selection_summary.json')))
json.dump(dict(grid=out, Jbar=A_['Jbar'], D3=A_['D'][3], sel=A_['sel']), open(os.path.join(RESULTS, 'm_grid.json'), 'w'))
for k, v in out.items(): print(k, {a: round(b_, 3) for a, b_ in v.items()})
