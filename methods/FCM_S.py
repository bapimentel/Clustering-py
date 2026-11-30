# Partitional fuzzy clustering methods based on adaptive quadratic distances
# https://www.sciencedirect.com/science/article/abs/pii/S0165011406002557
# (vectorized / optimized)
#
# NOTE: the original update_membership relies on Python operator precedence
# ("**" binds tighter than "/"), so the inner term is
#     (d + eps) / (denom + eps)**expo
# rather than ((d + eps) / (denom + eps))**expo. That exact (quirky) formula
# is preserved here for numerical equivalence with the original.

import numpy as np


def FCM_S(data, centers, parM):
    max_iteration = 100
    J = np.iinfo(np.int32).max
    count = 0
    P = initialize_prototypes(data, centers)
    W = initialize_weights(data, centers)
    Ubefore = None
    Jbefore = J + 1.0

    while abs(Jbefore - J) > 0.000001 and count < max_iteration:
        count += 1
        U = update_membership(data, P, parM, W)
        W = update_weights(data, P, U, parM)
        P = update_prototypes(data, U, parM)
        Jbefore = J
        J = update_criterion(U, data, W, P, parM)
        Ubefore = U

    L = get_partition(Ubefore)
    result = [J, L, Ubefore, count, 0]
    return result


def initialize_prototypes(data, centers):
    return np.array([data[c] for c in centers])


def initialize_weights(data, centers):
    nVar = data.shape[1]
    return np.ones(nVar)


def update_prototypes(data, memberships, parM):
    delta = memberships ** parM  # Shape: (nObj, nProt)
    numerator = delta.T @ data   # Shape: (nProt, nVar)
    denom = delta.sum(axis=0)[:, np.newaxis]
    return numerator / denom


def update_weights(data, prototypes, memberships, parM):
    nProt, nVar = prototypes.shape
    um = memberships ** parM  # (nObj, nProt)
    diff2 = (data[:, np.newaxis, :] - prototypes[np.newaxis, :, :]) ** 2  # (nObj, nProt, nVar)
    # sum_val[h] = sum_i sum_obj um[:,i] * diff2[:,i,h]  (does not depend on j)
    sum_val = np.einsum('oi,oih->h', um, diff2)  # Shape: (nVar,)
    prod = np.prod(sum_val) ** (1.0 / nVar)
    W = prod / (sum_val + 1e-10)
    return W


def update_membership(data, prototypes, parM, weight):
    diff = data[:, np.newaxis, :] - prototypes[np.newaxis, :, :]  # (nObj, nProt, nVar)
    WD = np.sum(weight[np.newaxis, np.newaxis, :] * np.square(diff), axis=2)  # (nObj, nProt)

    expo = 1.0 / (parM - 1.0)
    D = WD + 1e-7
    # total[i,k] = (D[i,k]) * S[i], with S[i] = sum_kk D[i,kk]**(-expo)
    S = (D ** (-expo)).sum(axis=1, keepdims=True)
    U = 1.0 / (D * S)
    return U


def update_criterion(memberships, data, weight, prototypes, parM):
    delta = memberships ** parM
    diff = data[:, np.newaxis, :] - prototypes[np.newaxis, :, :]
    d = np.sum(weight[np.newaxis, np.newaxis, :] * diff ** 2, axis=2)
    return np.sum(delta * d)


def get_partition(memberships):
    return np.argmax(memberships, axis=1)
