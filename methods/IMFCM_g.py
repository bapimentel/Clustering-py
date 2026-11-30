# GPU version of IMFCM written with CuPy (needs an NVIDIA GPU and the cupy package).
# Note: it stops after at most 10 iterations, while methods/IMFCM.py uses 100.

import cupy as cp

def IMFCM_g(data, centers, parM, parAlpha=1.0):
    data = cp.asarray(data)
    maxIteration = 10
    J = cp.iinfo(cp.int32).max
    count = 0
    P = initialize_prototypes(data, centers)
    A = initialize_weights(data, centers)
    Ubefore = 0
    Jbefore = J + 1.0
    
    while cp.abs(Jbefore - J) > 0.0001 and count < maxIteration:
        count += 1
        D = update_distances(data, P, A, parAlpha)
        U = update_membership(D, parM)
        A = compute_aij(U)
        P = update_prototypes(data, U, parM)
        Jbefore = J
        J = update_criterion(U, D, parM)
        Ubefore = U

    M = cp.ones((len(centers), data.shape[1]))
    memb = aggregate_matrix(Ubefore, M)
    L = get_partition(memb)
    
    indices = compute_interpretation_indices(Ubefore, data, P, parM)
    
    result = [J, L, memb, count, 0, indices]
    return result

def initialize_prototypes(data, centers):
    nVar = data.shape[1]
    nProt = len(centers)
    P = cp.zeros((nProt, nVar))
    for k in range(nProt):
        P[k, :] = data[centers[k], :]
    return P

def initialize_weights(data, centers):
    nVar = data.shape[1]
    nProt = len(centers)
    A = cp.ones((nProt, nVar))
    return A

def update_prototypes(data, memberships, parM):
    nVar = data.shape[1]
    nProt = memberships[0].shape[1]
    P = cp.zeros((nProt, nVar))
    for i in range(nVar):
        membership = memberships[i]
        weighted_memberships = membership ** parM
        numerator = cp.sum(data[:, i, cp.newaxis] * weighted_memberships, axis=0)
        denominator = cp.sum(weighted_memberships, axis=0)
        P[:, i] = numerator / denominator
    return P

def update_distances(data, prototypes, weights, parAlpha):
    nObj = data.shape[0]
    nProt = prototypes.shape[0]
    nVar = data.shape[1]

    D = cp.zeros((nVar, nObj, nProt))

    weight_factors = cp.exp(1.0 - weights[:, :, cp.newaxis] / weights[:, cp.newaxis, :])

    for i in range(nVar):
        diff = data[:, i, cp.newaxis] - prototypes[cp.newaxis, :, i]
        distance = diff ** 2.0
        weighted_sum = cp.sum(weight_factors[:, i, :] * (data[:, cp.newaxis, :] - prototypes[cp.newaxis, :, :]) ** 2.0, axis=2)
        D[i] = (1.0/parAlpha) * distance + parAlpha * weighted_sum

    return D

def update_membership(distances, parM):
    nObj = distances[0].shape[0]
    nProt = distances[0].shape[1]
    nVar = len(distances)
    U = []
    
    distances_stacked = cp.stack(distances)
    exponent = 1.0 / (parM - 1.0)
    
    for v in range(nVar):
        Uvar = cp.zeros((nObj, nProt))
        for i in range(nObj):
            d = distances_stacked[v, i, :]
            d_reshaped = d[:, None, None]
            dd_reshaped = distances_stacked[:, i, :][None, :, :]
            ratio = (d_reshaped + 1e-7) / (dd_reshaped + 1e-7)
            ratio_pow = ratio ** exponent
            total = cp.sum(ratio_pow, axis=(1,2))
            Uvar[i, :] = total ** (-1.0)
        U.append(Uvar)
    return U

def update_criterion(memberships, distances, parM):
    J = 0
    nVar = len(distances)
    for i in range(nVar):
        J += cp.sum((memberships[i] ** parM) * distances[i])
    return J

def aggregate_matrix(memberships, M):
    nObj = memberships[0].shape[0]
    nProt = memberships[0].shape[1]
    nVar = len(memberships)
    memb = cp.zeros((nObj, nProt))

    for j in range(nObj):
        row_sum = 0
        for k in range(nProt):
            total = 0
            for i in range(nVar):
                total += M[k, i] * memberships[i][j, k]
                row_sum += M[k, i] * memberships[i][j, k]
            memb[j, k] = total
        for k in range(nProt):
            memb[j, k] /= row_sum
    return memb

def compute_aij(memberships):
    memberships = cp.stack(memberships)
    total = cp.sum(memberships, axis=(0,1))
    M = cp.sum(memberships, axis=1) / total
    return M.T

def get_partition(memb):
    nObj = memb.shape[0]
    L = cp.zeros(nObj, dtype=cp.int32)
    for i in range(nObj):
        L[i] = cp.argmax(memb[i, :])
    return L

#######################################################################
#   INTERPRETATION FUNCTIONS
#######################################################################

def compute_overall_centroid(u, x, m):
    nObj, nVar = x.shape
    nProt = u[0].shape[1]
    z = cp.zeros(nVar)
    for j in range(nVar):
        numerator = 0.0
        denominator = 0.0
        for i in range(nProt):
            numerator += cp.sum((u[j][:, i] ** m) * x[:, j])
            denominator += cp.sum(u[j][:, i] ** m)
        z[j] = numerator / denominator
    return z

def compute_overall_dispersion(u, x, z, M, m):
    nObj = x.shape[0]
    nProt = M.shape[0]
    nVar = x.shape[1]
    T = 0.0
    for k in range(nObj):
        for i in range(nProt):
            for j in range(nVar):
                term1 = (x[k, j] - z[j]) ** 2
                term2 = 0.0
                for l in range(nVar):
                    term2 += cp.exp(1 - M[i, j] / M[i, l]) * (x[k, l] - z[l]) ** 2
                T += (u[j][k, i] ** m) * (term1 + term2)
    return T

def compute_within_cluster_dispersion(u, x, y, M, m):
    nObj = x.shape[0]
    nProt = M.shape[0]
    nVar = x.shape[1]
    J = 0.0
    for k in range(nObj):
        for i in range(nProt):
            for j in range(nVar):
                term1 = (x[k, j] - y[i, j]) ** 2
                term2 = 0.0
                for l in range(nVar):
                    term2 += cp.exp(1 - M[i, j] / M[i, l]) * (x[k, l] - y[i, l]) ** 2
                J += (u[j][k, i] ** m) * (term1 + term2)
    return J

def compute_between_cluster_dispersion(u, y, z, M, m):
    nObj = u[0].shape[0]
    nProt = M.shape[0]
    nVar = len(u)
    B = 0.0
    for k in range(nObj):
        for i in range(nProt):
            for j in range(nVar):
                term1 = (y[i, j] - z[j]) ** 2
                term2 = 0.0
                for l in range(nVar):
                    term2 += cp.exp(1 - M[i, j] / M[i, l]) * (y[i, l] - z[l]) ** 2
                B += (u[j][k, i] ** m) * (term1 + term2)
    return B

def compute_interpretation_indices(u, x, y, m):
    z = compute_overall_centroid(u, x, m)
    M = compute_aij(u)
    T = compute_overall_dispersion(u, x, z, M, m)
    J = compute_within_cluster_dispersion(u, x, y, M, m)
    B = compute_between_cluster_dispersion(u, y, z, M, m)
    return {"T": T, "J": J, "B": B}
