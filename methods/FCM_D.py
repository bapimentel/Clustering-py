# Partitional fuzzy clustering methods based on adaptive quadratic distances
# https://www.sciencedirect.com/science/article/abs/pii/S0165011406002557
# (vectorized / optimized)

import numpy as np


def FCM_D(data, centers, parM):
    data = np.asarray(data, dtype=float)

    if not np.all(np.isfinite(data)):
        raise ValueError("FCM_D received data with NaN or infinite values.")

    maxIteration = 100
    J = np.iinfo(np.int32).max

    count = 0
    P = initialize_prototypes(data, centers)
    W = initialize_weights(data, centers)
    Ubefore = 0
    Jbefore = J + 1.0
    while abs(Jbefore - J) > 0.0001 and count < maxIteration:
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
    return data[np.asarray(centers), :].astype('float64')


def initialize_membership(data, centers):
    nObj = data.shape[0]
    nProt = len(centers)
    return np.random.rand(nObj, nProt)


def initialize_weights(data, centers):
    nProt = len(centers)
    nVar = data.shape[1]
    return np.ones((nProt, nVar))


def update_prototypes(data, memberships, parM):
    delta = np.power(memberships, parM)
    numerator = np.dot(delta.T, data)
    denominator = np.sum(delta, axis=0)[:, np.newaxis]
    denominator = np.maximum(denominator, np.finfo(float).tiny)
    return numerator / denominator


def update_weights(data, prototypes, memberships, parM):
    u = np.power(memberships, parM)
    diff = data[:, np.newaxis, :] - prototypes[np.newaxis, :, :]
    dispersion = np.sum(u[:, :, np.newaxis] * np.square(diff), axis=0)

    tiny = np.finfo(float).tiny
    dispersion_safe = np.maximum(dispersion, tiny)

    log_geometric_mean = np.mean(np.log(dispersion_safe), axis=1, keepdims=True)
    geometric_mean = np.exp(log_geometric_mean)

    W = geometric_mean / dispersion_safe
    return W


def update_membership(data, prototypes, parM, weight):
    # Fully vectorized version of the weighted-distance membership update:
    # U[i,k] = [ sum_kk ((WD[i,k]+eps) / (WD[i,kk]+eps))**(1/(m-1)) ]^-1
    diff = data[:, np.newaxis, :] - prototypes[np.newaxis, :, :]  # (nObj, nProt, nVar)
    WD = np.sum(weight[np.newaxis, :, :] * np.square(diff), axis=2)  # (nObj, nProt)

    D = WD + 1e-7
    expo = 1.0 / (parM - 1.0)
    invD = D ** (-expo)
    U = invD / invD.sum(axis=1, keepdims=True)
    return U


def update_criterion(memberships, data, weight, prototypes, parM):
    delta = np.power(memberships, parM)
    diff = data[:, np.newaxis, :] - prototypes[np.newaxis, :, :]
    weighted_distances = np.sum(weight[np.newaxis, :, :] * np.square(diff), axis=2)
    return np.sum(delta * weighted_distances)


def get_partition(memberships):
    return np.argmax(memberships, axis=1)
