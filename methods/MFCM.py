# A multivariate fuzzy c-means method (vectorized / optimized)
# https://www.sciencedirect.com/science/article/abs/pii/S1568494612005686

import numpy as np


def MFCM(data, centers, parM):
    max_iteration = 100
    J = np.iinfo(np.int32).max
    count = 0
    P = initialize_prototypes(data, centers)
    Ubefore = None
    Jbefore = J + 1.0

    while Jbefore - J > 0.0001 and count < max_iteration:
        count += 1
        D = update_distances(data, P)
        U = update_membership(D, parM)
        P = update_prototypes(data, U, parM)
        Jbefore = J
        J = update_criterion(U, D, parM)
        Ubefore = U

    M = np.ones((len(centers), data.shape[1]))
    memb = aggregate_matrix(Ubefore, M)
    L = get_partition(memb)

    result = [J, L, memb, count, 0]
    return result


def initialize_prototypes(data, centers):
    return np.array([data[c] for c in centers])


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


def update_distances(data, prototypes):
    nObj = data.shape[0]
    nProt = prototypes.shape[0]
    nVar = data.shape[1]

    D = np.zeros((nVar, nObj, nProt))
    for i in range(nVar):
        diff = data[:, i, np.newaxis] - prototypes[np.newaxis, :, i]
        D[i] = diff ** 2.0

    return D


def update_membership(distances, parM):
    # Mathematically, total(i,v,k) = sum_{vv,kk} ((d_v_i_k+eps)/(d_vv_i_kk+eps))**expo
    # does not actually depend on (v, k) through the denominator sum, since the
    # numerator factors out: total = (d_v_i_k+eps)**expo * S[i], with
    # S[i] = sum_{vv,kk} (d_vv_i_kk+eps)**(-expo). This removes the per-object
    # Python loop entirely.
    exponent = 1.0 / (parM - 1.0)
    eps = 1e-7

    Dstack = np.stack(distances) + eps  # Shape: (nVar, nObj, nProt)
    invD = Dstack ** (-exponent)        # Shape: (nVar, nObj, nProt)
    S = invD.sum(axis=(0, 2))           # Shape: (nObj,)

    U = invD / S[np.newaxis, :, np.newaxis]
    return [U[v] for v in range(U.shape[0])]


def update_criterion(memberships, distances, parM):
    J = 0
    nVar = len(distances)
    for i in range(nVar):
        J += np.sum((memberships[i] ** parM) * distances[i])
    return J


def aggregate_matrix(memberships, M):
    Ustack = np.stack(memberships)  # Shape: (nVar, nObj, nProt)
    numerator = np.einsum('ki,ijk->jk', M, Ustack)  # Shape: (nObj, nProt)
    row_sum = numerator.sum(axis=1, keepdims=True)
    return numerator / row_sum


def compute_aij(memberships):
    memberships = np.stack(memberships)
    total = np.sum(memberships, axis=(0, 1))
    M = np.sum(memberships, axis=1) / total
    return M.T


def get_partition(memb):
    return np.argmax(memb, axis=1)
