import numpy as np


def IMFCM3(data, centers, parM, parAlpha=1.0):
    maxIteration = 100
    J = np.iinfo(np.int32).max
    count = 0
    P = initialize_prototypes(data, centers)
    A = initialize_weights(data, centers)
    Ubefore = 0
    Jbefore = J + 1.0

    while abs(Jbefore - J) > 0.0001 and count < maxIteration:
        count += 1
        D = update_distances(data, P, A, parAlpha)
        U = update_membership(D, parM)
        A = compute_aij(U)
        P = update_prototypes(data, U, parM)
        Jbefore = J
        J = update_criterion(U, D, parM)
        Ubefore = U

    M = np.ones((len(centers), data.shape[1]))
    memb = aggregate_matrix(Ubefore, M)
    L = get_partition(memb)

    indices = compute_interpretation_indices(Ubefore, data, P, parM)

    result = [J, L, memb, count, 0, indices]
    return result


def initialize_prototypes(data, centers):
    nVar = data.shape[1]
    nProt = len(centers)
    P = np.zeros((nProt, nVar))
    for k in range(nProt):
        P[k, :] = data[centers[k], :]
    return P


def initialize_weights(data, centers):
    nVar = data.shape[1]
    nProt = len(centers)
    return np.ones((nProt, nVar))


def update_prototypes(data, memberships, parM):
    nVar = data.shape[1]
    nProt = memberships[0].shape[1]
    P = np.zeros((nProt, nVar))
    for i in range(nVar):
        membership = memberships[i]
        weighted_memberships = membership ** parM
        numerator = np.sum(data[:, i, np.newaxis] * weighted_memberships, axis=0)
        denominator = np.sum(weighted_memberships, axis=0)
        P[:, i] = numerator / denominator
    return P


def update_distances(data, prototypes, weights, parAlpha):
    nObj = data.shape[0]
    nProt = prototypes.shape[0]
    nVar = data.shape[1]

    D = np.zeros((nVar, nObj, nProt))
    weight_factors = np.exp(1.0 - weights[:, :, np.newaxis] / weights[:, np.newaxis, :])

    for i in range(nVar):
        diff = data[:, i, np.newaxis] - prototypes[np.newaxis, :, i]
        distance = diff ** 2.0
        weighted_sum = np.sum(weight_factors[:, i, :] * (data[:, np.newaxis, :] - prototypes[np.newaxis, :, :]) ** 2.0, axis=2)
        D[i] = (1.0 / parAlpha) * distance + parAlpha * weighted_sum

    return D


def update_membership(distances, parM):
    # See MFCM.py: the double sum over (vv,kk) factors into a per-object
    # normalizer S[i] independent of (v,k), removing the per-object loop.
    exponent = 1.0 / (parM - 1.0)
    eps = 1e-7

    Dstack = np.stack(distances) + eps  # (nVar, nObj, nProt)
    invD = Dstack ** (-exponent)
    S = invD.sum(axis=(0, 2))  # (nObj,)

    U = invD / S[np.newaxis, :, np.newaxis]
    return [U[v] for v in range(U.shape[0])]


def update_criterion(memberships, distances, parM):
    J = 0
    nVar = len(distances)
    for i in range(nVar):
        J += np.sum((memberships[i] ** parM) * distances[i])
    return J


def aggregate_matrix(memberships, M):
    Ustack = np.stack(memberships)  # (nVar, nObj, nProt)
    numerator = np.einsum('ki,ijk->jk', M, Ustack)  # (nObj, nProt)
    row_sum = numerator.sum(axis=1, keepdims=True)
    return numerator / row_sum


def compute_aij(memberships):
    nVar = len(memberships)
    p = 2.0 / (1.0 + 2 ** (0.1 * nVar))
    Ustack = np.stack(memberships) ** p  # (nVar, nObj, nProt)
    CS = Ustack.sum(axis=1)  # (nVar, nProt)
    total = CS.sum(axis=0)  # (nProt,)
    return (CS / total[np.newaxis, :]).T


def get_partition(memb):
    return np.argmax(memb, axis=1)


#######################################################################
# INTERPRETATION - indices computed from the formulas provided
# (not from the equations of the PDF). Same section as in IMFCM.py.
# Reuses compute_aij(u), defined above.
#######################################################################


def compute_overall_centroid(u, x, m):
    x = np.asarray(x, dtype=float)
    U = np.asarray(u, dtype=float)
    p = x.shape[1]
    if U.ndim != 3 or U.shape[0] != p or U.shape[1] != x.shape[0]:
        raise ValueError("The memberships must have shape (nVar, nObj, nProt).")

    W = U ** m
    masses = W.sum(axis=(1, 2))
    if np.any(masses <= 0):
        raise ValueError("The centroid is not defined for a variable without mass.")

    return np.einsum('pki,kp->p', W, x) / masses


def _interpretation_ssq(u, x, y, m):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    U = np.asarray(u, dtype=float)

    if x.ndim != 2 or y.ndim != 2 or U.ndim != 3:
        raise ValueError("x, y and the memberships must be arrays with 2, 2 and 3 dimensions.")

    n, p = x.shape
    c = y.shape[0]
    if y.shape != (c, p) or U.shape != (p, n, c):
        raise ValueError(f"Incompatible shapes: x={x.shape}, y={y.shape}, U={U.shape}.")
    if m <= 1:
        raise ValueError("The fuzzifier m must be greater than 1.")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("The data and the prototypes must be finite.")
    if not np.all(np.isfinite(U)) or np.any(U < 0):
        raise ValueError("The memberships must be finite and non-negative.")

    A = np.asarray(compute_aij(u), dtype=float)
    if A.shape != (c, p) or not np.all(np.isfinite(A)) or np.any(A <= 0):
        raise ValueError("The weights a_ij must be finite and strictly positive.")

    z = compute_overall_centroid(u, x, m)

    # E[i,j,l] = exp(1 - a_ij/a_il), with no clipping for a single variable.
    E = np.exp(1.0 - A[:, :, None] / A[:, None, :])

    # U[k,i,j] = u[k,i,j]^m in the notation of the attached text.
    W = np.transpose(U ** m, (1, 2, 0))

    # T_ij: sum over k of the distances to the overall centroid.
    delta_T = (x - z[None, :]) ** 2                  # (n,p)
    cross_T = np.einsum('ijl,kl->kij', E, delta_T)    # (n,c,p)
    T_ij = np.sum(W * (delta_T[:, None, :] + cross_T), axis=0)

    # J_ij: sum over k of the distances to the prototypes.
    delta_J = (x[:, None, :] - y[None, :, :]) ** 2   # (n,c,p)
    cross_J = np.einsum('ijl,kil->kij', E, delta_J)  # (n,c,p)
    J_ij = np.sum(W * (delta_J + cross_J), axis=0)

    # B_ij: prototype-centroid distance, which does not depend on k.
    delta_B = (y - z[None, :]) ** 2                  # (c,p)
    cross_B = np.einsum('ijl,il->ij', E, delta_B)    # (c,p)
    B_ij = W.sum(axis=0) * (delta_B + cross_B)

    return T_ij, J_ij, B_ij


def _ratio(numerator, denominator):
    a, b = np.broadcast_arrays(
        np.asarray(numerator, dtype=float),
        np.asarray(denominator, dtype=float)
    )
    return np.divide(a, b,
                     out=np.full(a.shape, np.nan, dtype=float),
                     where=np.abs(b) > 1e-15)


def compute_interpretation_indices(u, x, y, m):
    T_ij, J_ij, B_ij = _interpretation_ssq(u, x, y, m)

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
        'COR_ij': _ratio(B_ij, T_j[None, :]),
        'CTR_ij': _ratio(B_ij, B_i[:, None]),
        'CE_ij': _ratio(B_ij, B),
    }


def validate_interpretation_indices(u, x, y, m, atol=1e-9):
    T_ij, J_ij, B_ij = _interpretation_ssq(u, x, y, m)
    result = compute_interpretation_indices(u, x, y, m)
    T, J, B = T_ij.sum(), J_ij.sum(), B_ij.sum()

    if min(T, J, B) <= 0:
        raise ValueError("The relative indices require positive T, J and B.")

    identities = {
        'sum_T_rel': result['T_rel'].sum(),
        'sum_J_rel': result['J_rel'].sum(),
        'sum_B_rel': result['B_rel'].sum(),
        'sum_CTR_j': result['CTR_j'].sum(),
        'sum_CE_ij': result['CE_ij'].sum(),
    }
    for name, value in identities.items():
        if not np.isclose(value, 1.0, atol=atol, rtol=atol):
            raise AssertionError(f"{name} = {value} (expected 1).")

    if not np.allclose(result['CTR_ij'].sum(axis=1), 1.0, atol=atol, rtol=atol):
        raise AssertionError("The rows of CTR_ij must sum to 1.")
    if not np.allclose(result['CE_ij'].sum(axis=1), result['B_rel'], atol=atol, rtol=atol):
        raise AssertionError("The row sums of CE_ij differ from B_rel.")
    if not np.allclose(result['COR_ij'].sum(axis=0), result['COR_j'], atol=atol, rtol=atol):
        raise AssertionError("The sum of COR_ij over clusters differs from COR_j.")

    # The identity T = J + B appears in the text provided, but it may not hold
    # with the prototypes and the centroid of the equations given.
    # The residual is reported; the values are NOT corrected artificially.
    return {
        'normalizations': identities,
        'T': float(T),
        'J': float(J),
        'B': float(B),
        'T_minus_J_minus_B': float(T - (J + B)),
        'relative_decomposition_error': float(abs(T - J - B) / max(abs(T), 1e-15)),
        'max_residual_per_cluster_variable': float(np.max(np.abs(T_ij - J_ij - B_ij))),
    }
