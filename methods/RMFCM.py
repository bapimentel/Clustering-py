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
#
# The dict at position 5 of the result holds lambda and, with interpretation=True (default),
# the partition and cluster interpretation indices of Section 4 of Pimentel & de Souza
# (Neurocomputing 174, 2016, 946-965), adapted to the RMFCM: see interpretation_indices().

import time

import numpy as np


def RMFCM(data, centers, parM, lam=1e-3, tol=1e-6, max_iteration=300, interpretation=True):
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
    info = {'lambda': float(lam)}
    if interpretation:
        # Computed after the clock stops: elapsed is the clustering time only.
        info.update(interpretation_indices(data, U, Z, parM, lam, P))
    result = [J, L, Z, count, elapsed, info]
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


# ---------------------------------------------------------------------------
# Partition and cluster interpretation (Section 4 of Pimentel & de Souza, 2016)
#
# The sums of squares of the paper are written with the weights of the criterion,
#     w_ijk = u_ijk^m + lam * z_ik^m,      z_ik = sum_l u_ilk     (lam = 0: MFCM),
# so that J below is the RMFCM criterion itself:
#     g_j  = sum_ik w_ijk x_kj / sum_ik w_ijk                      overall centre (minimizes T_j)
#     T_ij = sum_k w_ijk (x_kj - g_j)^2                            overall dispersion
#     J_ij = sum_k w_ijk (x_kj - v_ij)^2                           within-cluster dispersion
#     B_ij = (sum_k w_ijk) (v_ij - g_j)^2                          between-cluster dispersion
# and T_ij = J_ij + B_ij for every (i, j) because v_ij is the w-weighted mean of
# variable j (prototype update of the RMFCM). Sums over j give T_i, J_i, B_i, over i
# give T_j, J_j, B_j, and over both T, J, B. Indices (same keys as the IMFCM files):
#     R = B/T;  COR_j = B_j/T_j;  CTR_j = B_j/B;                    partition
#     T_rel = T_i/T;  J_rel = J_i/J;  B_rel = B_i/B;                 cluster
#     COR_ij = B_ij/T_j;  CTR_ij = B_ij/B_i;  CE_ij = B_ij/B         cluster x variable
# Also returned: T, J, B, T_ij, J_ij, B_ij, the prototypes V, the centre g and the masses
# omega_ij = sum_k w_ijk, which vary with j inside a cluster (B_ij = omega_ij (v_ij - g_j)^2).
# The prototypes are those of the update applied to the final memberships; at
# convergence they coincide with the prototypes of the last iteration up to the
# tolerance, and the identity holds exactly (no residual).
# ---------------------------------------------------------------------------

def interpretation_ssq(data, memberships, Z, parM, lam, previous=None):
    """T_ij, J_ij, B_ij (c x p), prototypes V (c x p), overall centre g (p,) and masses
    omega_ij = sum_k w_ijk (c x p)."""
    X = np.asarray(data, dtype=float)
    Wt = _weights(np.asarray(memberships, dtype=float), np.asarray(Z, dtype=float), parM, lam)  # (p, n, c)
    mass = Wt.sum(axis=1).T                                       # (c, p): sum_k w_ijk
    if previous is None:
        previous = np.full(mass.shape, np.nan)
    V = _prototypes_from_weights(X, Wt, np.asarray(previous, dtype=float))
    total = mass.sum(axis=0)
    g = np.divide(np.einsum('jki,kj->j', Wt, X), total, out=np.full(total.shape, np.nan), where=total > 0)
    # A prototype coordinate (or a variable) without mass has no weight in any sum: its
    # undefined value (NaN) is replaced by 0 in the sums only, and returned as NaN.
    g0 = np.where(np.isfinite(g), g, 0.0)
    V0 = np.where(np.isfinite(V), V, 0.0)
    T_ij = np.einsum('jki,kj->ij', Wt, (X - g0) ** 2)
    diff = X.T[:, :, np.newaxis] - V0.T[:, np.newaxis, :]         # (p, n, c)
    J_ij = (Wt * diff * diff).sum(axis=1).T
    B_ij = mass * (V0 - g0) ** 2
    return T_ij, J_ij, B_ij, np.where(mass > 0, V, np.nan), g, mass


def _ratio(numerator, denominator):
    a, b = np.broadcast_arrays(np.asarray(numerator, dtype=float), np.asarray(denominator, dtype=float))
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=np.abs(b) > 1e-15)


def interpretation_indices(data, memberships, Z, parM, lam, previous=None):
    """Partition and cluster interpretation indices of the RMFCM (see the section header)."""
    T_ij, J_ij, B_ij, V, g, mass = interpretation_ssq(data, memberships, Z, parM, lam, previous)
    T_i, J_i, B_i = T_ij.sum(axis=1), J_ij.sum(axis=1), B_ij.sum(axis=1)
    T_j, B_j = T_ij.sum(axis=0), B_ij.sum(axis=0)
    T, J, B = T_i.sum(), J_i.sum(), B_i.sum()
    return {
        'R': float(_ratio(B, T)),
        'COR_j': _ratio(B_j, T_j),
        'CTR_j': _ratio(B_j, B),
        'T_rel': _ratio(T_i, T),
        'J_rel': _ratio(J_i, J),
        'B_rel': _ratio(B_i, B),
        'COR_ij': _ratio(B_ij, T_j[np.newaxis, :]),
        'CTR_ij': _ratio(B_ij, B_i[:, np.newaxis]),
        'CE_ij': _ratio(B_ij, B),
        'T': float(T), 'J': float(J), 'B': float(B),
        'T_ij': T_ij, 'J_ij': J_ij, 'B_ij': B_ij,
        'prototypes': V, 'center': g, 'mass': mass,
    }
