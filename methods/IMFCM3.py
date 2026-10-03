import numpy as np


def IMFCM3(data, centers, parM, parAlpha=1.0):
    maxIteration = 100
    J = np.iinfo(np.int32).max
    count = 0
    P = initialize_prototypes(data, centers)
    A = initialize_pesos(data, centers)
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


def initialize_pesos(data, centers):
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


def update_distances(data, prototypes, pesos, parAlpha):
    nObj = data.shape[0]
    nProt = prototypes.shape[0]
    nVar = data.shape[1]

    D = np.zeros((nVar, nObj, nProt))
    weight_factors = np.exp(1.0 - pesos[:, :, np.newaxis] / pesos[:, np.newaxis, :])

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
    soma0 = numerator.sum(axis=1, keepdims=True)
    return numerator / soma0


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
#   INTERPRETATION (vectorized)
#######################################################################


def compute_overall_centroid(u, x, m):
    nVar = x.shape[1]
    z = np.zeros(nVar)
    for j in range(nVar):
        Usum_j = np.sum(u[j] ** m, axis=1)  # sum over prototypes, shape (nObj,)
        z[j] = np.dot(Usum_j, x[:, j]) / np.sum(Usum_j)
    return z


def compute_overall_dispersion(u, x, z, M, m):
    nObj, nVar = x.shape
    nProt = M.shape[0]

    diffsq = (x - z[np.newaxis, :]) ** 2  # (nObj, nVar)
    W = np.exp(1.0 - M[:, :, None] / M[:, None, :])  # (nProt, nVar, nVar)
    term2 = np.einsum('kl,ijl->kij', diffsq, W)  # (nObj, nProt, nVar)
    total = diffsq[:, np.newaxis, :] + term2  # (nObj, nProt, nVar)

    # NOTE: faithfully reproduces the original's index reuse: the "i" loop
    # (0..nProt-1, nProt taken from M) indexes directly into u[j]'s columns,
    # so when M has been sliced to a subset of rows (interpretation indices
    # for a single cluster), u is NOT re-sliced to match -- it always uses
    # the first `nProt` columns of u[j].
    Ustack = np.stack(u)[:, :, :nProt] ** m  # (nVar, nObj, nProt)
    Upow_t = np.transpose(Ustack, (1, 2, 0))  # (nObj, nProt, nVar)

    return np.sum(Upow_t * total)


def compute_within_cluster_dispersion(u, x, y, M, m):
    nObj, nVar = x.shape
    nProt = M.shape[0]

    diff = x[:, np.newaxis, :] - y[np.newaxis, :, :]  # (nObj, nProt, nVar)
    diffsq = diff ** 2
    W = np.exp(1.0 - M[:, :, None] / M[:, None, :])  # (nProt, nVar, nVar)
    term2 = np.einsum('kil,ijl->kij', diffsq, W)
    total = diffsq + term2

    Ustack = np.stack(u)[:, :, :nProt] ** m
    Upow_t = np.transpose(Ustack, (1, 2, 0))

    return np.sum(Upow_t * total)


def compute_between_cluster_dispersion(u, y, z, M, m):
    nProt = M.shape[0]
    nVar = len(u)

    diffsq = (y - z[np.newaxis, :]) ** 2  # (nProt, nVar)
    W = np.exp(1.0 - M[:, :, None] / M[:, None, :])  # (nProt, nVar, nVar)
    term2 = np.einsum('il,ijl->ij', diffsq, W)  # (nProt, nVar)
    inner = diffsq + term2

    Ustack = np.stack(u)[:, :, :nProt] ** m  # (nVar, nObj, nProt)
    ColSum = Ustack.sum(axis=1)  # (nVar, nProt)

    return np.sum(inner * ColSum.T)


def compute_interpretation_indices(u, x, y, m):
    z = compute_overall_centroid(u, x, m)
    M = compute_aij(u)

    T = compute_overall_dispersion(u, x, z, M, m)
    J = compute_within_cluster_dispersion(u, x, y, M, m)
    B = compute_between_cluster_dispersion(u, y, z, M, m)

    R = B / T

    COR_j = np.zeros(x.shape[1])
    CTR_j = np.zeros(x.shape[1])
    for j in range(x.shape[1]):
        T_j = compute_overall_dispersion([u[j]], x[:, j:j+1], z[j:j+1], M[:, j:j+1], m)
        B_j = compute_between_cluster_dispersion([u[j]], y[:, j:j+1], z[j:j+1], M[:, j:j+1], m)
        COR_j[j] = B_j / T_j
        CTR_j[j] = B_j / B

    T_i = np.zeros(y.shape[0])
    J_i = np.zeros(y.shape[0])
    B_i = np.zeros(y.shape[0])
    for i in range(y.shape[0]):
        T_i[i] = compute_overall_dispersion(u, x, z, M[i:i+1, :], m)
        J_i[i] = compute_within_cluster_dispersion(u, x, y[i:i+1, :], M[i:i+1, :], m)
        B_i[i] = compute_between_cluster_dispersion(u, y[i:i+1, :], z, M[i:i+1, :], m)

    T_rel = T_i / T
    J_rel = J_i / J
    B_rel = B_i / B

    COR_ij = np.zeros((y.shape[0], x.shape[1]))
    CTR_ij = np.zeros((y.shape[0], x.shape[1]))
    CE_ij = np.zeros((y.shape[0], x.shape[1]))
    for i in range(y.shape[0]):
        for j in range(x.shape[1]):
            T_ij = compute_overall_dispersion([u[j]], x[:, j:j+1], z[j:j+1], M[i:i+1, j:j+1], m)
            B_ij = compute_between_cluster_dispersion([u[j]], y[i:i+1, j:j+1], z[j:j+1], M[i:i+1, j:j+1], m)
            COR_ij[i, j] = B_ij / T_ij
            CTR_ij[i, j] = B_ij / B_i[i]
            CE_ij[i, j] = B_ij / B

    indices = {
        'R': R,
        'COR_j': COR_j,
        'CTR_j': CTR_j,
        'T_rel': T_rel,
        'J_rel': J_rel,
        'B_rel': B_rel,
        'COR_ij': COR_ij,
        'CTR_ij': CTR_ij,
        'CE_ij': CE_ij
    }
    return indices

