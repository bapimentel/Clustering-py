# # Fuzzy clustering with a fuzzy covariance matrix
# # https://ieeexplore.ieee.org/abstract/document/4046215


# import numpy as np


# def GK(data, centers, parM):
    
#     maxIteration = 100
#     J = np.iinfo(np.int32).max
#     count = 0
#     P = initialize_prototypes(data, centers)
#     Ubefore = initialize_membership(data, centers)
#     Jbefore = J + 1.0
    
#     while abs(Jbefore - J) > 0.000001 and count < maxIteration:
#         count += 1
#         M = update_matrix_covariance(data, P, Ubefore, parM)
#         D = update_distances_mahalanobis(data, P, M)
#         U = update_membership(D, parM)
#         P = update_prototypes(data, U, parM)
#         Jbefore = J
#         J = update_criterion(U, D, parM)
#         Ubefore = U
    
#     L = get_partition(Ubefore)
#     result = [J, L, Ubefore, count, 0]
#     return result

# def initialize_prototypes(data, centers):
#     nVar = data.shape[1]
#     nProt = len(centers)
#     P = np.zeros((nProt, nVar))
#     for k in range(nProt):
#         P[k, :] = data[centers[k], :]
#     return P

# def initialize_membership(data, centers):
#     nObj = data.shape[0]
#     nProt = len(centers)
#     U = np.random.rand(nObj, nProt)
#     for i in range(nObj):
#         U[i, :] /= np.sum(U[i, :])  # Normalize each row
#     return U

# def update_prototypes(data, memberships, parM):
#     nObj = data.shape[0]
#     nVar = data.shape[1]
#     nProt = memberships.shape[1]
#     P = np.zeros((nProt, nVar))
    
#     for k in range(nProt):
#         s = 0
#         ss = 0
#         for j in range(nObj):
#             delta = memberships[j, k] ** (parM + 0.0)
#             obj = data[j, :]
#             s += delta * obj
#             ss += delta
#         s = s / ss
#         P[k, :] = s
#     return P

# def update_matrix_covariance(data, prototypes, memberships, parM):
#     nObj = data.shape[0]
#     nVar = data.shape[1]
#     nProt = prototypes.shape[0]
#     M = []
    
#     for k in range(nProt):
#         Mprot = np.zeros((nVar, nVar))
#         soma = 0
#         for i in range(nObj):
#             obj = data[i, :]
#             prot = prototypes[k, :]
#             u = memberships[i, k] ** parM
#             soma += u
#             Mprot += u * np.outer(obj - prot, obj - prot)
#         Mprot /= soma
#         M.append(Mprot)
    
#     return M

# def update_distances_mahalanobis(data, prototypes, matrixCov):
#     nObj = data.shape[0]
#     nProt = prototypes.shape[0]
#     nVar = data.shape[1]
#     DM = np.zeros((nObj, nProt))
    
#     for j in range(nObj):
#         obj = data[j, :]
#         for k in range(nProt):
#             prot = prototypes[k, :]
#             dif = obj - prot
#             cov_inv = np.linalg.inv(matrixCov[k])
#             cov_det = np.linalg.det(matrixCov[k])
#             DM[j, k] = np.dot(np.dot(dif.T, cov_inv), dif) * (cov_det ** (1/nVar))
    
#     return DM

# def update_membership(distances, parM):
#     nObj = distances.shape[0]
#     nProt = distances.shape[1]
#     U = np.zeros((nObj, nProt))
    
#     for i in range(nObj):
#         for k in range(nProt):
#             d = distances[i, k]
#             soma = 0
#             for kk in range(nProt):
#                 dd = distances[i, kk]
#                 soma += ((d + 1e-7) / (dd + 1e-7)) ** (1.0 / (parM - 1.0))
#             soma = soma ** (-1.0)
#             U[i, k] = soma
    
#     return U

# def update_criterion(memberships, distances, parM):
#     J = 0
#     nObj = distances.shape[0]
#     nProt = distances.shape[1]
    
#     for j in range(nObj):
#         for k in range(nProt):
#             delta = memberships[j, k] ** (parM + 0.0)
#             distance = distances[j, k]
#             J += delta * distance
    
#     return J

# def get_partition(memberships):
#     nObj = memberships.shape[0]
#     L = np.zeros(nObj, dtype=int)
    
#     for i in range(nObj):
#         L[i] = np.argmax(memberships[i, :])
    
#     return L


import numpy as np

def GK(data, centers, parM, max_iter=100, tol=1e-6):
    n, p = data.shape
    c = len(centers)

    # Inicializações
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


# ============================
# Funções auxiliares otimizadas
# ============================

def initialize_membership(nObj, nProt):
    U = np.random.rand(nObj, nProt)
    U /= U.sum(axis=1, keepdims=True)
    return U

def update_prototypes(data, U, m):
    um = U ** m
    return (um.T @ data) / um.sum(axis=0)[:, None]

def update_matrix_covariance(data, P, U, m):
    nObj, nVar = data.shape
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

    # for k in range(nProt):
    #     cov_inv = np.linalg.inv(M[k])
    #     cov_det = np.linalg.det(M[k])
    #     dif = data - P[k]
    #     D[:, k] = np.einsum('ij,jk,ik->i', dif, cov_inv, dif) * (cov_det ** (1/nVar))
        
    for k in range(nProt):
        matrix = (M[k] + M[k].T) / 2.0    
        epsilon = 1e-8
        matrix = matrix + epsilon * np.eye(matrix.shape[0])    
        cov_inv = np.linalg.pinv(matrix)
        cov_det = np.linalg.det(matrix)    
        dif = data - P[k]        
        D[:, k] = np.einsum('ij,jk,ik->i', dif, cov_inv, dif) * (cov_det ** (1/nVar))

    return D

def update_membership(D, m):
    # Evita divisão por zero
    D = np.maximum(D, 1e-10)
    expo = 1.0 / (m - 1.0)
    invD = (1.0 / D) ** expo
    U = invD / invD.sum(axis=1, keepdims=True)
    return U

def update_criterion(U, D, m):
    return np.sum((U ** m) * D)

