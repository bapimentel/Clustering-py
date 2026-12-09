# Regularized Multivariate Fuzzy C-Means (RMFCM) (vectorized / optimized)
#
# Minimizes
#     J(U, V) = sum_{i,k,j} [u_ijk^m + lam * (sum_l u_ilk)^m] * d_ijk,   d_ijk = (x_kj - v_ij)^2
# subject to sum_{i,j} u_ijk = 1 and u_ijk >= 0 (MFCM when lam = 0).
#
# Same layout as MFCM.py: distances and memberships are lists with one (nObj, nProt)
# matrix per variable. The closed-form membership update is computed in O(n c p):
# for each pair (object k, group i)
#     S_ik = sum_j d_ijk^(-1/(m-1))          A_ik = sum_j d_ijk
#     C_ik = S_ik^(1-m) + lam * A_ik          (minimum cost of a unit mass in group i)
#     z_ik = C_ik^(-1/(m-1)) / sum_h C_hk^(-1/(m-1))     (membership of k to group i)
#     u_ijk = z_ik * d_ijk^(-1/(m-1)) / S_ik
# which is the update of Proposition 1. Zero dissimilarities are treated exactly:
# inside a group with zero coordinates the mass is spread uniformly over them (cost
# lam * A_ik); groups with zero unit cost take all the mass, split equally.
# Stops when |J(t) - J(t-1)| <= tol * max(1e-12, |J(t-1)|) or after max_iteration updates.

import time

import numpy as np


def RMFCM(data, centers, parM, lam=1e-3, tol=1e-6, max_iteration=300):
    start = time.process_time()
    data = np.asarray(data, dtype=float)
    P = initialize_prototypes(data, centers)

    D = update_distances(data, P)
    U, Z = update_membership(D, parM, lam)
    Wt = _weights(U, Z, parM, lam)
    J = float(np.vdot(Wt, D))
    count = 0

    while count < max_iteration:
        count += 1
        P = _prototypes_from_weights(data, Wt, P)
        D = update_distances(data, P)
        U, Z = update_membership(D, parM, lam)
        Wt = _weights(U, Z, parM, lam)
        Jbefore = J
        J = float(np.vdot(Wt, D))
        if abs(J - Jbefore) <= tol * max(1e-12, abs(Jbefore)):
            break

    L = get_partition(Z)
    elapsed = time.process_time() - start
    result = [J, L, Z, count, elapsed, {'lambda': float(lam)}]
    return result


def initialize_prototypes(data, centers):
    return np.array([data[c] for c in centers], dtype=float)


def update_distances(data, prototypes):
    # D[j] = (x_kj - v_ij)^2, shape (nVar, nObj, nProt)
    diff = data.T[:, :, np.newaxis] - prototypes.T[:, np.newaxis, :]
    return diff * diff


def _power(values, exponent):
    # values ** exponent, with the common cases m = 2 (exponent -1 or 2) done without pow.
    if exponent == -1.0:
        return 1.0 / values
    if exponent == 2.0:
        return values * values
    return values ** exponent


def update_membership(distances, parM, lam):
    exponent = 1.0 / (parM - 1.0)
    D = np.asarray(distances)                      # (nVar, nObj, nProt)
    A = D.sum(axis=0)                              # (nObj, nProt)
    zero = D <= 0.0
    if not zero.any():
        # Fast path: every dissimilarity is positive (closed form of Proposition 1).
        invD = _power(D, -exponent)
        S = invD.sum(axis=0)
        C = _power(S, 1.0 - parM) + lam * A
        W = _power(C, -exponent)
        Z = W / W.sum(axis=1, keepdims=True)
        U = invD * (Z / S)[np.newaxis]
        return U, Z
    any_zero = zero.any(axis=0)                    # (nObj, nProt)

    with np.errstate(divide='ignore'):
        invD = np.where(zero, 0.0, D) ** (-exponent)
    invD[zero] = 0.0
    S = invD.sum(axis=0)                           # (nObj, nProt)

    # Minimum cost of a unit mass in each group; the multivariate term vanishes
    # when some coordinate coincides with the prototype.
    with np.errstate(divide='ignore'):
        C = np.where(any_zero, 0.0, S ** (1.0 - parM)) + lam * A

    null_cost = C <= 0.0
    has_null = null_cost.any(axis=1)               # (nObj,)
    with np.errstate(divide='ignore'):
        W = np.where(null_cost, 0.0, C) ** (-exponent)
    W[null_cost] = 0.0
    if has_null.any():
        W[has_null] = null_cost[has_null].astype(float)
    Z = W / W.sum(axis=1, keepdims=True)           # (nObj, nProt)

    # Distribution of the mass of each group over the variables.
    share = np.empty_like(D)
    regular = ~any_zero
    with np.errstate(invalid='ignore', divide='ignore'):
        share[:] = invD / S[np.newaxis]
    if any_zero.any():
        nzero = zero.sum(axis=0)
        uniform = zero / np.maximum(nzero, 1)[np.newaxis]
        share = np.where(regular[np.newaxis], share, uniform)
    U = Z[np.newaxis] * share
    return U, Z


def update_prototypes(data, memberships, Z, parM, lam, previous):
    # v_ij = sum_k w_ijk x_kj / sum_k w_ijk, w_ijk = u_ijk^m + lam * z_ik^m
    return _prototypes_from_weights(data, _weights(memberships, Z, parM, lam), previous)


def _prototypes_from_weights(data, Wt, previous):
    numerator = np.matmul(data.T[:, np.newaxis, :], Wt)[:, 0, :].T  # (nProt, nVar)
    denominator = Wt.sum(axis=1).T                                 # (nProt, nVar)
    P = previous.copy()
    ok = denominator > 0.0
    P[ok] = numerator[ok] / denominator[ok]
    return P


def _weights(memberships, Z, parM, lam):
    # w_ijk = u_ijk^m + lam * z_ik^m
    Wt = _power(memberships, parM)
    if lam:
        Wt += lam * _power(Z, parM)[np.newaxis]
    return Wt


def update_criterion(memberships, Z, distances, parM, lam):
    return float(np.vdot(_weights(memberships, Z, parM, lam), distances))


def get_partition(memb):
    return np.argmax(memb, axis=1)
