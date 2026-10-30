"""Shared routines: fuzzifier grid, finite-difference derivatives (third-order rule), best-of-R fits,
IMFCM interpretation measures (Section 4 of the paper) and cluster-to-class matching."""
import numpy as np
from scipy.optimize import linear_sum_assignment
import algorithms as algs
GRID = [1.1, 1.3, 1.5, 1.7, 2.0, 2.2, 2.5, 2.7, 3.0, 3.2, 3.5, 3.7, 4.0, 4.3, 4.5, 4.7, 5.0]
C = 2
F = {'FCM': algs.fcm, 'GK': algs.gk,
     'FCM-S': lambda X_, V, m: algs.fcm_adapt(X_, V, m=m, per_cluster=False),
     'FCM-D': algs.fcm_adapt, 'MFCM': algs.mfcm, 'IMFCM': algs.imfcm}
def best_imfcm(P, m, R, seed=123):
    rng = np.random.default_rng(seed); b = None
    for _ in range(R):
        o = algs.imfcm(P, P[rng.choice(len(P), 2, replace=False)].copy(), m=m)
        if b is None or o[2] < b[2]: b = o
    return b
def bestf(f, Pd, m=2.0, R=200, seed=123):
    rng = np.random.default_rng(seed); b = None
    for _ in range(R):
        try: o = f(Pd, Pd[rng.choice(len(Pd), C, replace=False)].copy(), m=m)
        except Exception: continue
        if b is None or o[2] < b[2]: b = o
    return b
def derivs(Jb, grid=GRID):
    D = [np.array(Jb, float)]; h = np.diff(grid); G = len(grid)
    for r in range(3):
        prev = D[-1]; cur = np.empty(G)
        for g in range(G):
            if g == 0: cur[g] = (prev[1] - prev[0]) / h[0]
            elif g == G - 1: cur[g] = (prev[-1] - prev[-2]) / h[-1]
            else:
                sm = (prev[g] - prev[g - 1]) / h[g - 1]; sp = (prev[g + 1] - prev[g]) / h[g]
                cur[g] = (h[g] * sm + h[g - 1] * sp) / (h[g - 1] + h[g])
        D.append(cur)
    sel = []
    for r in (1, 2, 3):
        d = D[r]; idx = [g for g in range(1, len(d) - 1) if d[g] > max(d[g - 1], d[g + 1])]
        sel.append(grid[idx[0]] if idx else grid[int(np.argmax(d))])
    return D, sel
def indices(Pd, Uk, A, m=2.0):
    Um = Uk ** m; E = np.exp(1 - A[:, :, None] / A[:, None, :]); W = Um + np.einsum('kis,isj->kij', Um, E)
    Y = (W * Pd[:, None, :]).sum(0) / W.sum(0); z = (W * Pd[:, None, :]).sum((0, 1)) / W.sum((0, 1))
    T = (W * (Pd[:, None, :] - z) ** 2).sum(0); J = (W * (Pd[:, None, :] - Y[None]) ** 2).sum(0); B = (Y - z) ** 2 * W.sum(0)
    return dict(Y=Y, z=z, T=T, J=J, B=B)
def order_of(pred, yy):
    """Cluster indices ordered as [cluster matched to MI, cluster matched to normal] (Hungarian algorithm)."""
    Cm = np.array([[np.sum((pred == k) & (yy == l)) for l in (0, 1)] for k in range(C)]); r, cc = linear_sum_assignment(-Cm)
    return [k for k, _ in sorted({int(k): int(l) for k, l in zip(r, cc)}.items(), key=lambda kv: kv[1])]
