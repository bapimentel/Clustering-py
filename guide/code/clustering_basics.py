"""Didactic implementations of K-means, FCM, GK and MFCM.

Written for the step-by-step clustering guide. Every function follows the
formulas of the guide line by line and keeps the full iteration history, so
the numbers printed in the guide's tables can be regenerated.

The update rules are the same as in methods/KMeans.py, methods/FCM.py,
methods/GK.py and methods/MFCM.py of Clustering-py; only the bookkeeping
(history, exact handling of zero distances, deterministic GK start) differs.
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# Distances
# --------------------------------------------------------------------------
def squared_euclidean(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """d(x_j, y_i) = sum_v (x_jv - y_iv)^2 for every object j and prototype i.

    Returns an (n, k) matrix: row = object, column = group.
    """
    diff = X[:, None, :] - Y[None, :, :]
    return np.einsum("jiv,jiv->ji", diff, diff)


def adaptive_distance(X: np.ndarray, y: np.ndarray, A: np.ndarray) -> np.ndarray:
    """d_A(x_j, y) = (x_j - y)^T A (x_j - y) for every object j (GK distance)."""
    diff = X - y
    return np.einsum("jv,vw,jw->j", diff, A, diff)


# --------------------------------------------------------------------------
# Memberships
# --------------------------------------------------------------------------
def fuzzy_memberships(D: np.ndarray, m: float) -> np.ndarray:
    """u_ij = 1 / sum_l (d_ij / d_lj)^(1/(m-1)), rows of D are objects.

    If an object sits exactly on one (or more) prototypes, it belongs to
    them completely (shared equally if there are several), as in the
    original FCM derivation.
    """
    D = np.asarray(D, dtype=float)
    U = np.zeros_like(D)
    expo = 1.0 / (m - 1.0)
    for j, row in enumerate(D):
        zero = row <= 1e-12
        if zero.any():
            U[j, zero] = 1.0 / zero.sum()
        else:
            inv = row ** (-expo)
            U[j] = inv / inv.sum()
    return U


# --------------------------------------------------------------------------
# K-means (hard)
# --------------------------------------------------------------------------
def kmeans(X, Y0, max_iter=100):
    """Lecture version of K-means.

    Each iteration: (2.1) allocate every object to its nearest prototype,
    (2.2) recompute prototypes as group means, (2.3) update J.
    Stops when the partition no longer changes (then J no longer changes).
    """
    X = np.asarray(X, float)
    Y = np.asarray(Y0, float).copy()
    k = len(Y)
    history = []
    labels_prev = None
    for t in range(1, max_iter + 1):
        D = squared_euclidean(X, Y)
        labels = D.argmin(axis=1)
        Y_new = np.array([X[labels == i].mean(axis=0) if np.any(labels == i) else Y[i]
                          for i in range(k)])
        J = squared_euclidean(X, Y_new)[np.arange(len(X)), labels].sum()
        history.append(dict(t=t, Y_before=Y.copy(), D=D, labels=labels.copy(),
                            Y=Y_new.copy(), J=J))
        Y = Y_new
        if labels_prev is not None and np.array_equal(labels, labels_prev):
            break
        labels_prev = labels
    return dict(labels=labels, Y=Y, J=J, history=history, iterations=t)


# --------------------------------------------------------------------------
# Fuzzy C-Means
# --------------------------------------------------------------------------
def fcm(X, Y0, m=2.0, eps=1e-4, max_iter=100):
    """FCM as in methods/FCM.py: distances -> memberships -> prototypes -> J."""
    X = np.asarray(X, float)
    Y = np.asarray(Y0, float).copy()
    history = []
    J_prev = np.inf
    for t in range(1, max_iter + 1):
        D = squared_euclidean(X, Y)
        U = fuzzy_memberships(D, m)
        W = U ** m
        Y_new = (W.T @ X) / W.sum(axis=0)[:, None]
        J = float((W * D).sum())
        history.append(dict(t=t, Y_before=Y.copy(), D=D, U=U, Y=Y_new.copy(), J=J,
                            dJ=abs(J_prev - J)))
        Y = Y_new
        if abs(J_prev - J) < eps:
            break
        J_prev = J
    return dict(U=U, Y=Y, J=J, history=history, iterations=t,
                labels=U.argmax(axis=1))


# --------------------------------------------------------------------------
# Gustafson-Kessel
# --------------------------------------------------------------------------
def fuzzy_covariance(X, y, u, m):
    """F_i = sum_j u_ij^m (x_j - y_i)(x_j - y_i)^T / sum_j u_ij^m."""
    w = u ** m
    diff = X - y
    return (w[:, None] * diff).T @ diff / w.sum()


def norm_matrix(F, rho=1.0, reg=0.0):
    """A_i = (rho_i det F_i)^(1/p) F_i^{-1}  (so that det A_i = rho_i)."""
    p = F.shape[0]
    F = (F + F.T) / 2.0 + reg * np.eye(p)
    return (rho * np.linalg.det(F)) ** (1.0 / p) * np.linalg.inv(F)


def gk(X, Y0, m=2.0, eps=1e-4, max_iter=100, reg=1e-8):
    """Gustafson-Kessel.

    Iteration 1 uses A_i = I (no shape known yet, i.e. one FCM step);
    afterwards each iteration: distances (with A_i) -> memberships ->
    prototypes -> fuzzy covariance F_i and norm matrix A_i -> J.
    """
    X = np.asarray(X, float)
    Y = np.asarray(Y0, float).copy()
    k, p = Y.shape
    A = [np.eye(p) for _ in range(k)]
    history = []
    J_prev = np.inf
    for t in range(1, max_iter + 1):
        D = np.column_stack([adaptive_distance(X, Y[i], A[i]) for i in range(k)])
        U = fuzzy_memberships(D, m)
        W = U ** m
        Y_new = (W.T @ X) / W.sum(axis=0)[:, None]
        F = [fuzzy_covariance(X, Y_new[i], U[:, i], m) for i in range(k)]
        A_new = [norm_matrix(Fi, reg=reg) for Fi in F]
        J = float((W * D).sum())
        history.append(dict(t=t, Y_before=Y.copy(), A_before=[a.copy() for a in A], D=D,
                            U=U, Y=Y_new.copy(), F=F, A=A_new, J=J, dJ=abs(J_prev - J)))
        Y, A = Y_new, A_new
        if abs(J_prev - J) < eps:
            break
        J_prev = J
    return dict(U=U, Y=Y, F=F, A=A, J=J, history=history, iterations=t,
                labels=U.argmax(axis=1))


# --------------------------------------------------------------------------
# Multivariate Fuzzy C-Means
# --------------------------------------------------------------------------
def mfcm_memberships(Dv: np.ndarray, m: float) -> np.ndarray:
    """Dv has shape (n, k, p): d_ijv = (x_jv - y_iv)^2.

    u_ijv = 1 / sum_h sum_w (d_ijv / d_hjw)^(1/(m-1)); for each object the
    k*p memberships add up to 1.
    """
    n, k, p = Dv.shape
    U = np.zeros_like(Dv, dtype=float)
    expo = 1.0 / (m - 1.0)
    for j in range(n):
        block = Dv[j]
        zero = block <= 1e-12
        if zero.any():
            U[j][zero] = 1.0 / zero.sum()
        else:
            inv = block ** (-expo)
            U[j] = inv / inv.sum()
    return U


def mfcm(X, Y0, m=2.0, eps=1e-4, max_iter=100):
    """MFCM as in methods/MFCM.py (membership per group AND per variable)."""
    X = np.asarray(X, float)
    Y = np.asarray(Y0, float).copy()
    history = []
    J_prev = np.inf
    for t in range(1, max_iter + 1):
        Dv = (X[:, None, :] - Y[None, :, :]) ** 2          # (n, k, p)
        Uv = mfcm_memberships(Dv, m)                         # (n, k, p)
        W = Uv ** m
        Y_new = np.einsum("jiv,jv->iv", W, X) / W.sum(axis=0)
        J = float((W * Dv).sum())
        history.append(dict(t=t, Y_before=Y.copy(), Dv=Dv, Uv=Uv, U=Uv.sum(axis=2),
                            Y=Y_new.copy(), J=J, dJ=abs(J_prev - J)))
        Y = Y_new
        if abs(J_prev - J) < eps:
            break
        J_prev = J
    U = Uv.sum(axis=2)
    return dict(Uv=Uv, U=U, Y=Y, J=J, history=history, iterations=t,
                labels=U.argmax(axis=1))


# --------------------------------------------------------------------------
# Reading per-variable memberships
# --------------------------------------------------------------------------
def share_matrix(Uv):
    """A = [a_iv]: share of group i's membership carried by variable v.

    Same as compute_aij in methods/MFCM.py.
    Uv has shape (n, k, p); A has shape (k, p) and each row adds up to 1.
    """
    S = Uv.sum(axis=0)
    return S / S.sum(axis=1, keepdims=True)


def votes(Uv):
    """pi_ijv = u_ijv / sum_h u_hjv: the group that variable v alone points to.

    Returns (weights, votes): weights[j, v] = sum_h u_hjv is how much of
    object j's membership goes through variable v, and u_ijv = weights * votes.
    """
    w = Uv.sum(axis=1, keepdims=True)
    k = Uv.shape[1]
    pi = np.divide(Uv, w, out=np.full_like(Uv, 1.0 / k), where=w > 0)   # a silent variable votes evenly
    return w[:, 0, :], pi


def vote_matrix(Uv, labels=None):
    """V = [v_iv]: mean vote of variable v for group i among the objects of group i."""
    _, pi = votes(Uv)
    if labels is None:
        labels = Uv.sum(axis=2).argmax(axis=1)
    k = Uv.shape[1]
    return np.array([pi[labels == i, i, :].mean(axis=0) for i in range(k)])


# --------------------------------------------------------------------------
# Several random starts, keep the lowest J (as Clustering-py's execute())
# --------------------------------------------------------------------------
def best_of(method, X, k, n_starts=50, seed=42, **kw):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_starts):
        idx = rng.choice(len(X), size=k, replace=False)
        res = method(X, np.asarray(X)[idx], **kw)
        if best is None or res["J"] < best["J"]:
            best = res
            best["start"] = idx
    return best
