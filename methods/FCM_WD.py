# Fuzzy C-means clustering algorithms with weighted membership and distance
# https://www.worldscientific.com/doi/abs/10.1142/S0218488522500143
# (vectorized / optimized -- the original implementation used four nested
# pure-Python loops per update step; every update below is rewritten as a
# small number of NumPy broadcasts, using the algebraic fact that each
# "sum over kk/h of a ratio" term factors into a per-row normalizer times a
# term that no longer depends on the paired index.)

import numpy as np


def FCM_WD(data, centers, parM):
    maxIteration = 100
    J = np.iinfo(np.int32).max
    count = 0
    P = initialize_prototypes(data, centers)
    W = initialize_weights(data, centers)
    W2 = initialize_weights2(data, centers)
    Ubefore = 0
    Jbefore = J + 1.0

    while abs(Jbefore - J) > 0.0001 and count < maxIteration:
        count += 1
        U = update_membership(data, P, parM, W, W2)
        W = update_weights(data, P, U, parM, W2)
        W2 = update_weights2(data, P, U, parM, W)
        P = update_prototypes(data, U, parM, W)
        Jbefore = J
        J = update_criterion(U, data, P, parM, W, W2)
        Ubefore = U

    L = get_partition(Ubefore)
    result = [J, L, Ubefore, count, 0]
    return result


def initialize_prototypes(data, centers):
    return data[np.asarray(centers), :].astype('float64')


def initialize_membership(data, centers):
    nObj = data.shape[0]
    nProt = len(centers)
    return np.random.rand(nObj, nProt)


def initialize_weights(data, centers):
    nObj = data.shape[0]
    nProt = len(centers)
    return np.ones((nObj, nProt))


def initialize_weights2(data, centers):
    nProt = len(centers)
    nVar = data.shape[1]
    return np.ones((nProt, nVar))


def _weighted_dist(data, prototypes, weight2):
    # WD[i, k] = sum_v weight2[k, v] * (data[i, v] - prototypes[k, v])**2
    diff = data[:, np.newaxis, :] - prototypes[np.newaxis, :, :]  # (nObj, nProt, nVar)
    return np.sum(weight2[np.newaxis, :, :] * diff ** 2, axis=2)  # (nObj, nProt)


def update_prototypes(data, memberships, parM, weight):
    delta = (memberships / (weight + 1e-7)) ** parM  # (nObj, nProt)
    numerator = delta.T @ data
    denominator = delta.sum(axis=0)[:, np.newaxis]
    return numerator / denominator


def update_weights(data, prototypes, memberships, parM, weight2):
    # W[k,i] = 1 / sum_j ((u_i*d_i + eps)/(u_j*d_j + eps))**(-1/(m+1))
    # with d_i = WD[k,i] (uses weight2 row i) and u_i = memberships[k,i]**m.
    UM = memberships ** parM
    WD = _weighted_dist(data, prototypes, weight2)
    UD = UM * WD + 1e-7

    beta = -1.0 / (parM + 1.0)
    invterm = UD ** (-beta)
    S = invterm.sum(axis=1, keepdims=True)
    return invterm / S


def update_weights2(data, prototypes, memberships, parM, weight):
    # dispersion(i,h) = sum_k u(k,i) * (data[k,h]-prototypes[i,h])**2
    # W2[i,j] = (prod_h dispersion(i,h))**(1/nVar) / dispersion(i,j)
    nProt, nVar = prototypes.shape
    u = (memberships / (weight + 1e-7)) ** parM  # (nObj, nProt)
    diff2 = (data[:, np.newaxis, :] - prototypes[np.newaxis, :, :]) ** 2  # (nObj, nProt, nVar)
    dispersion_ih = np.einsum('ki,kih->ih', u, diff2)  # (nProt, nVar)

    product_i = np.prod(dispersion_ih, axis=1) ** (1.0 / nVar)  # (nProt,)
    return product_i[:, np.newaxis] / dispersion_ih


def update_membership(data, prototypes, parM, weight, weight2):
    # U[i,k] = B[i,k] / sum_kk B[i,kk], with
    # B[i,k] = (WD[i,k]+eps)**(-expo1) * (weight[i,k]+eps)**(expo2)
    WD = _weighted_dist(data, prototypes, weight2)

    expo1 = 1.0 / (parM - 1.0)
    expo2 = parM / (parM - 1.0)

    Dw = WD + 1e-7
    Ww = weight + 1e-7

    B = (Dw ** (-expo1)) * (Ww ** expo2)
    S = B.sum(axis=1, keepdims=True)
    return B / S


def update_criterion(memberships, data, prototypes, parM, weight, weight2):
    delta = (memberships / (weight + 1e-7)) ** parM
    distance = _weighted_dist(data, prototypes, weight2)
    return np.sum(delta * distance)


def get_partition(memberships):
    return np.argmax(memberships, axis=1)
