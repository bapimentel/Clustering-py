"""External and diagnostic evaluation of one selected partition.

Legacy metrics are taken from the repository metrics.py (ARI, NMI arithmetic, FR,
FARI/FJ of Anderson et al. as implemented, fuzzy silhouette). Because the pair count
a = (sum N^2 - n)/2 of the legacy FARI/FJ can be negative for fuzzy memberships
(audit, Section 11.0), the co-association extension is computed separately
(FARI_co, FJ_co): q_kl = sum_i z_ik z_il, t_kl = 1(y_k = y_l). It is a control of one
specific extension, not the bibliographic definition.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_samples

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import metrics as legacy  # noqa: E402


def coassoc_counts(Z, y):
    """(a, b, c', d) of the co-association extension, in O(n c)."""
    Z = np.asarray(Z, float)
    y = np.asarray(y)
    n = len(y)
    _, codes = np.unique(y, return_inverse=True)
    R = np.zeros((n, codes.max() + 1))
    R[np.arange(n), codes] = 1.0
    N = Z.T @ R
    diag = float(np.sum(Z * Z))
    a = 0.5 * (float(np.sum(N ** 2)) - diag)
    P = 0.5 * (float(np.sum(Z.sum(axis=0) ** 2)) - diag)
    nh = R.sum(axis=0)
    T = float(np.sum(nh * (nh - 1)) / 2.0)
    M = n * (n - 1) / 2.0
    return a, P - a, T - a, M - P - T + a, P, T, M


def fari_co(Z, y):
    a, b, c, d, P, T, M = coassoc_counts(Z, y)
    exp = P * T / M
    den = 0.5 * (P + T) - exp
    return (a - exp) / den if den != 0 else np.nan


def fj_co(Z, y):
    a, b, c, d, P, T, M = coassoc_counts(Z, y)
    den = a + b + c
    return a / den if den > 0 else np.nan


def align(pred, y, c):
    """Hungarian alignment of predicted clusters to classes (maximizing agreement).
    Returns mapping array map[cluster] = class."""
    K = max(c, int(np.max(y)) + 1)
    M = np.zeros((K, K))
    for a, b in zip(pred, y):
        M[a, b] += 1
    r, col = linear_sum_assignment(-M)
    mp = np.arange(K)
    mp[r] = col
    return mp


def minority_scores(pred, y, c):
    """Precision, recall and F1 of the smallest true group after alignment."""
    mp = align(pred, y, c)
    yp = mp[pred]
    sizes = np.bincount(y, minlength=c)
    g = int(np.argmin(sizes))
    tp = np.sum((yp == g) & (y == g))
    fp = np.sum((yp == g) & (y != g))
    fn = np.sum((yp != g) & (y == g))
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
    return prec, rec, f1


def proto_error(mus, V, scale):
    """E_V (sum of Euclidean distances, optimal matching) and the normalized RMSE per
    dimension divided by the population marginal sd (scale). NaN rows of V -> NaN."""
    mus = np.asarray(mus, float)
    V = np.asarray(V, float)
    if not np.all(np.isfinite(V)):
        return np.nan, np.nan
    cost = np.linalg.norm(mus[:, None, :] - V[None, :, :], axis=2)
    r, col = linear_sum_assignment(cost)
    ev = float(cost[r, col].sum())
    sc = np.where(scale > 0, scale, np.nan)
    diff = (mus[r] - V[col]) / sc
    nrmse = float(np.sqrt(np.nanmean(diff ** 2)))
    return ev, nrmse


def induced_prototypes(X, Z, m):
    W = np.asarray(Z, float) ** m
    s = W.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (W.T @ X) / s[:, None]


def membership_error(Z, q, pred, y, c):
    """E_U = (1/nc) sum (delta_ik - q_ik)^2 after aligning clusters to the classes."""
    mp = align(pred, y, c)
    Za = np.zeros_like(q)
    for k in range(c):
        if mp[k] < c:
            Za[:, mp[k]] = Z[:, k]
    return float(np.mean((Za - q) ** 2))


def evaluate(X, y, Z, labels, m, mus, q=None, V_native=None, scale=None, clean=None, with_silhouette=False):
    """Every score of one selected partition (dict). Population quantities (mus, q,
    scale) are used for evaluation only."""
    y = np.asarray(y)
    # Hard partition = argmax of the aggregated memberships for every method (ties ->
    # lowest cluster index, numpy convention); the methods' own label vectors coincide
    # with it but FCM returns 1-based labels.
    labels = np.argmax(np.asarray(Z, float), axis=1)
    c = Z.shape[1]
    out = {"ARI": adjusted_rand_score(y, labels),
           "NMI": normalized_mutual_info_score(y, labels, average_method="arithmetic")}
    for name, fn in [("FR", lambda: legacy.FR_Index(Z, y)), ("FARI", lambda: legacy.fuzzy_ari(Z, y)),
                     ("FJ", lambda: legacy.fuzzy_jaccard(Z, y)), ("FARI_co", lambda: fari_co(Z, y)),
                     ("FJ_co", lambda: fj_co(Z, y))]:
        try:
            out[name] = float(fn())
        except (ValueError, ZeroDivisionError, FloatingPointError):
            out[name] = np.nan
    if with_silhouette:
        try:
            s = silhouette_samples(X, labels)
            out["FS"] = legacy.fuzzy_silhouette(Z, s)
        except (ValueError, FloatingPointError):
            out["FS"] = np.nan
    pr, rc, f1 = minority_scores(labels, y, c)
    out.update(min_prec=pr, min_rec=rc, min_f1=f1)
    occ = np.bincount(labels, minlength=c)
    out["n_occupied"] = int(np.sum(occ > 0))
    out["largest_share"] = float(occ.max() / len(labels))
    out["mass_min"] = float(Z.sum(axis=0).min())
    if mus is None:   # data-dependent transformation: no population means in this representation
        out.update(EV_ind=np.nan, EVn_ind=np.nan)
        if clean is not None and not clean.all():
            out["ARI_clean"] = adjusted_rand_score(y[clean], labels[clean])
        return out
    if scale is None:
        scale = X.std(axis=0)
    Vi = induced_prototypes(X[:, : len(mus[0])], Z, m) if X.shape[1] >= len(mus[0]) else None
    ev_i, nr_i = proto_error(mus, Vi, scale[: len(mus[0])]) if Vi is not None else (np.nan, np.nan)
    out.update(EV_ind=ev_i, EVn_ind=nr_i)
    if V_native is not None:
        ev_n, nr_n = proto_error(mus, np.asarray(V_native)[:, : len(mus[0])], scale[: len(mus[0])])
        out.update(EV_nat=ev_n, EVn_nat=nr_n)
    if q is not None:
        out["EU"] = membership_error(Z, q, labels, y, c)
    if clean is not None and not clean.all():
        out["ARI_clean"] = adjusted_rand_score(y[clean], labels[clean])
    return out
