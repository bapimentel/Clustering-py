# Fuzzy clustering with a fuzzy covariance matrix
# https://ieeexplore.ieee.org/abstract/document/4046215
#
# The original methods/GK.py was already numpy-vectorized (no per-object
# Python loops); this copy keeps the same logic as the optimized branch of
# the original file, with the dead legacy (pure-Python) implementation
# removed for clarity. Only loops over the (tiny) number of clusters remain.

import numpy as np


def GK(data, centers, parM, max_iter=100, tol=1e-6):
    n, p = data.shape
    c = len(centers)

    P = data[centers, :].copy()
    U = initialize_membership(n, c)
    J = np.inf
    count = 0

    while count < max_iter:
        count += 1
        M = update_matrix_covariance(data, P, U, parM)
        D = update_distances_mahalanobis(data, P, M)
        U_new = update_membership(D, parM)
        P = update_prototypes(data, U_new, parM)
        J_new = update_criterion(U_new, D, parM)

        if abs(J_new - J) < tol:
            break

        U, J = U_new, J_new

    L = np.argmax(U, axis=1)
    return [J, L, U, count, 0]


def initialize_membership(nObj, nProt):
    U = np.random.rand(nObj, nProt)
    U /= U.sum(axis=1, keepdims=True)
    return U


def update_prototypes(data, U, m):
    um = U ** m
    return (um.T @ data) / um.sum(axis=0)[:, None]


def update_matrix_covariance(data, P, U, m):
    nProt = P.shape[0]
    um = U ** m
    M = []

    for k in range(nProt):
        dif = data - P[k]
        Mk = (um[:, k][:, None] * dif).T @ dif / um[:, k].sum()
        M.append(Mk)

    return M


def update_distances_mahalanobis(data, P, M):
    nObj, nVar = data.shape
    nProt = P.shape[0]
    D = np.zeros((nObj, nProt))

    for k in range(nProt):
        matrix = (M[k] + M[k].T) / 2.0
        epsilon = 1e-8
        matrix = matrix + epsilon * np.eye(matrix.shape[0])
        cov_inv = np.linalg.pinv(matrix)
        cov_det = np.linalg.det(matrix)
        dif = data - P[k]
        D[:, k] = np.einsum('ij,jk,ik->i', dif, cov_inv, dif) * (cov_det ** (1 / nVar))

    return D


def update_membership(D, m):
    D = np.maximum(D, 1e-10)
    expo = 1.0 / (m - 1.0)
    invD = (1.0 / D) ** expo
    U = invD / invD.sum(axis=1, keepdims=True)
    return U


def update_criterion(U, D, m):
    return np.sum((U ** m) * D)
