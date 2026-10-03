



import numpy as np


def IMFCM2(data, centers, parM, parAlpha=1.0):
    maxIteration = 100
    J = np.iinfo(np.int32).max
    count = 0
    P = initialize_prototypes(data, centers)
    A = initialize_pesos(data, centers)
    Ubefore = 0
    Jbefore = J + 1.0
    # Abefore = np.array(A)+1.0
    # limiteA = 0.01#1.0/data.shape[1]
    
    while abs(Jbefore - J) > 0.0001 and count < maxIteration:
        count += 1
        D = update_distances(data, P, A, parAlpha)
        U = update_membership(D, parM)
        # Abefore = np.array(A)
        A = compute_aij(U)
        P = update_prototypes(data, U, parM)
        Jbefore = J
        J = update_criterion(U, D, parM)
        Ubefore = U
        # print(np.linalg.norm(A - Abefore))
        # print(np.sum(np.abs(A - Abefore)))
        # print(A.sum(axis=0)) # importancia das variaveis
        
    #print(A)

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
    A = np.ones((nProt, nVar))
    return A

# def update_prototypes(data, memberships, parM):
#     nObj = data.shape[0]
#     nVar = data.shape[1]
#     nProt = memberships[0].shape[1]
#     P = np.zeros((nProt, nVar))
    
#     for i in range(nVar):
#         for k in range(nProt):
#             s = 0
#             ss = 0
#             for j in range(nObj):
#                 delta = memberships[i][j, k] ** (parM + 0.0)
#                 obj = data[j, i]
#                 s += delta * obj
#                 ss += delta
#             s = s / ss
#             P[k, i] = s
#     return P

def update_prototypes(data, memberships, parM):
    # nObj = data.shape[0]  # Number of objects
    nVar = data.shape[1]  # Number of variables
    nProt = memberships[0].shape[1]  # Number of prototypes
    P = np.zeros((nProt, nVar))
    for i in range(nVar):
        membership = memberships[i]  # Shape: (nObj, nProt)
        weighted_memberships = membership ** parM  # Shape: (nObj, nProt)
        numerator = np.sum(data[:, i, np.newaxis] * weighted_memberships, axis=0)  # Shape: (nProt,)
        denominator = np.sum(weighted_memberships, axis=0)  # Shape: (nProt,)
        P[:, i] = numerator / denominator
    return P

# def update_distances(data, prototypes, pesos):
#     nObj = data.shape[0]
#     nProt = prototypes.shape[0]
#     nVar = data.shape[1]
#     D = []
    
#     for i in range(nVar):
#         Dvar = np.zeros((nObj, nProt))
#         for j in range(nObj):
#             obj = data[j, i]
#             for k in range(nProt):
#                 prot = prototypes[k, i]
#                 distance = (obj - prot) ** 2.0
#                 soma = 0.0
#                 for ii in range(nVar):
#                     soma += (np.exp(1.0 - pesos[k, i] / pesos[k, ii])) * ((data[j, ii] - prototypes[k, ii]) ** 2.0)
#                 Dvar[j, k] = distance + soma
#         D.append(Dvar)
#     return D

def update_distances(data, prototypes, pesos, parAlpha):
    nObj = data.shape[0]  # Number of objects
    nProt = prototypes.shape[0]  # Number of prototypes
    nVar = data.shape[1]  # Number of variables

    # Initialize the distance array
    D = np.zeros((nVar, nObj, nProt))

    # Precompute the weight factors
    weight_factors = np.exp(1.0 - pesos[:, :, np.newaxis] / pesos[:, np.newaxis, :])

    for i in range(nVar):
        # Compute the squared differences between data and prototypes for the i-th variable
        diff = data[:, i, np.newaxis] - prototypes[np.newaxis, :, i]
        distance = diff ** 2.0

        # Compute the weighted sum of squared differences for all variables
        weighted_sum = np.sum(weight_factors[:, i, :] * (data[:, np.newaxis, :] - prototypes[np.newaxis, :, :]) ** 2.0, axis=2)

        # Combine the distance and weighted sum
        D[i] = (1.0/parAlpha)*distance + parAlpha*weighted_sum
        # D[i] = weighted_sum

    return D

# def update_membership(distances, parM):
#     nObj = distances[0].shape[0]
#     nProt = distances[0].shape[1]
#     nVar = len(distances)
#     U = []
    
#     for v in range(nVar):
#         Uvar = np.zeros((nObj, nProt))
#         for i in range(nObj):
#             for k in range(nProt):
#                 d = distances[v][i, k]
#                 soma = 0
#                 for vv in range(nVar):
#                     for kk in range(nProt):
#                         dd = distances[vv][i, kk]
#                         soma += ((d + 1e-7) / (dd + 1e-7)) ** (1.0 / (parM - 1.0))
#                 soma = soma ** (-1.0)
#                 Uvar[i, k] = soma
#         U.append(Uvar)
#     return U

def update_membership(distances, parM):
    nObj = distances[0].shape[0]
    nProt = distances[0].shape[1]
    nVar = len(distances)
    U = []
    
    # Stack all distances into a single 3D array for efficient computation
    distances_stacked = np.stack(distances)  # Shape: (nVar, nObj, nProt)
    
    # Precompute the exponent term
    exponent = 1.0 / (parM - 1.0)
    
    for v in range(nVar):
        Uvar = np.zeros((nObj, nProt))
        for i in range(nObj):
            # Extract the distance for the current object i and variable v
            d = distances_stacked[v, i, :]  # Shape: (nProt,)
            
            # Reshape d to (nProt, 1, 1) for broadcasting
            d_reshaped = d[:, None, None]  # Shape: (nProt, 1, 1)
            
            # Reshape distances_stacked[:, i, :] to (1, nVar, nProt) for broadcasting
            dd_reshaped = distances_stacked[:, i, :][None, :, :]  # Shape: (1, nVar, nProt)
            
            # Compute the ratio (d + 1e-7) / (dd + 1e-7) for all vv and kk
            ratio = (d_reshaped + 1e-7) / (dd_reshaped + 1e-7)  # Shape: (nProt, nVar, nProt)
            
            # Raise the ratio to the power of the exponent
            ratio_pow = ratio ** exponent  # Shape: (nProt, nVar, nProt)
            
            # Sum over vv and kk
            soma = np.sum(ratio_pow, axis=(1, 2))  # Shape: (nProt,)
            
            # Compute the final membership value
            Uvar[i, :] = soma ** (-1.0)
        
        U.append(Uvar)
    
    return U




def update_criterion(memberships, distances, parM):
    J = 0
    nVar = len(distances)
    
    for i in range(nVar):
        J += np.sum((memberships[i] ** parM) * distances[i])
    
    return J

def aggregate_matrix(memberships, M):
    nObj = memberships[0].shape[0]
    nProt = memberships[0].shape[1]
    nVar = len(memberships)
    memb = np.zeros((nObj, nProt))
    
    for j in range(nObj):
        soma0 = 0
        for k in range(nProt):
            soma = 0
            for i in range(nVar):
                soma += M[k, i] * memberships[i][j, k]
                soma0 += M[k, i] * memberships[i][j, k]
            memb[j, k] = soma
        for k in range(nProt):
            memb[j, k] /= soma0
    return memb

def compute_aij(memberships):
    # nObj = memberships[0].shape[0]
    nProt = memberships[0].shape[1]
    nVar = len(memberships)
    M = np.ones((nProt, nVar))
    
    for j in range(nProt):
        for k in range(nVar):
            # M[j, k] = np.sum(memberships[k][:, j])
            M[j, k] = np.sum(memberships[k][:, j]**(2.0/(nVar-1.0)))
            # M[j, k] = np.sum(memberships[k][:, j]**(2.0/(1.0+2**(0.1*nVar))))
            # M[j, k] = M[j, k] = np.sum(memberships[k][:, j]**(0.8))
            # M[j, k] = M[j, k] = np.sum(memberships[k][:, j]**(2.0/(2*np.log(nVar)-1.0)))
            soma = 0
            for kk in range(nVar):
                # soma += np.sum(memberships[kk][:, j])
                soma += np.sum(memberships[kk][:, j]**(2.0/(nVar-1.0)))
                # soma += np.sum(memberships[kk][:, j]**(2.0/(1.0+2**(0.1*nVar))))
                # soma += np.sum(memberships[kk][:, j]**(0.8))
                # soma += np.sum(memberships[kk][:, j]**(2.0/(2*np.log(nVar)-1.0)))
            M[j, k] /= soma
    return M

# def compute_aij(memberships):
#     nVar = len(memberships)
#     memberships = np.stack(memberships)  # Shape: (nVar, nObj, nProt)
#     p = 1.0 / (nVar - 1.0)
#     memberships_p = memberships ** p
#     soma = np.sum(memberships_p, axis=(0, 1))  # Sum over variables and objects for each prototype
#     M = np.sum(memberships_p, axis=1) / soma  # Normalize per prototype
#     return M.T  # Shape: (nProt, nVar)

def get_partition(memb):
    nObj = memb.shape[0]
    L = np.zeros(nObj, dtype=int)
    
    for i in range(nObj):
        L[i] = np.argmax(memb[i, :])
    return L






#######################################################################
#   INTEPRETATION
#######################################################################


def compute_overall_centroid(u, x, m):
    """
    Compute the overall centroid z.
    
    Parameters:
    u (list of np.ndarray): List of membership matrices, one for each variable.
    x (np.ndarray): Data matrix of shape (nObj, nVar).
    m (float): Fuzziness parameter.
    
    Returns:
    z (np.ndarray): Overall centroid of shape (nVar,).
    """
    nObj, nVar = x.shape
    nProt = u[0].shape[1]
    
    z = np.zeros(nVar)
    for j in range(nVar):
        numerator = 0.0
        denominator = 0.0
        for i in range(nProt):
            numerator += np.sum((u[j][:, i] ** m) * x[:, j])
            denominator += np.sum(u[j][:, i] ** m)
        z[j] = numerator / denominator
    return z


def compute_overall_dispersion(u, x, z, M, m):
    """
    Compute the overall dispersion T.
    
    Parameters:
    u (list of np.ndarray): List of membership matrices, one for each variable.
    x (np.ndarray): Data matrix of shape (nObj, nVar).
    z (np.ndarray): Overall centroid of shape (nVar,).
    M (np.ndarray): Relative contribution matrix of shape (nProt, nVar).
    m (float): Fuzziness parameter.
    
    Returns:
    T (float): Overall dispersion.
    """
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
                    term2 += np.exp(1 - M[i, j] / M[i, l]) * (x[k, l] - z[l]) ** 2
                T += (u[j][k, i] ** m) * (term1 + term2)
    return T


def compute_within_cluster_dispersion(u, x, y, M, m):
    """
    Compute the within-cluster dispersion J.
    
    Parameters:
    u (list of np.ndarray): List of membership matrices, one for each variable.
    x (np.ndarray): Data matrix of shape (nObj, nVar).
    y (np.ndarray): Cluster prototypes of shape (nProt, nVar).
    M (np.ndarray): Relative contribution matrix of shape (nProt, nVar).
    m (float): Fuzziness parameter.
    
    Returns:
    J (float): Within-cluster dispersion.
    """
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
                    term2 += np.exp(1 - M[i, j] / M[i, l]) * (x[k, l] - y[i, l]) ** 2
                J += (u[j][k, i] ** m) * (term1 + term2)
    return J


def compute_between_cluster_dispersion(u, y, z, M, m):
    """
    Compute the between-cluster dispersion B.
    
    Parameters:
    u (list of np.ndarray): List of membership matrices, one for each variable.
    y (np.ndarray): Cluster prototypes of shape (nProt, nVar).
    z (np.ndarray): Overall centroid of shape (nVar,).
    M (np.ndarray): Relative contribution matrix of shape (nProt, nVar).
    m (float): Fuzziness parameter.
    
    Returns:
    B (float): Between-cluster dispersion.
    """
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
                    term2 += np.exp(1 - M[i, j] / M[i, l]) * (y[i, l] - z[l]) ** 2
                B += (u[j][k, i] ** m) * (term1 + term2)
    return B


def compute_interpretation_indices(u, x, y, m):
    """
    Compute all interpretation indices.
    
    Parameters:
    u (list of np.ndarray): List of membership matrices, one for each variable.
    x (np.ndarray): Data matrix of shape (nObj, nVar).
    y (np.ndarray): Cluster prototypes of shape (nProt, nVar).
    m (float): Fuzziness parameter.
    
    Returns:
    indices (dict): Dictionary containing all interpretation indices.
    """
    # Compute the overall centroid z
    z = compute_overall_centroid(u, x, m)
    
    # Compute the relative contribution matrix M
    M = compute_aij(u)
    
    # Compute overall, within-cluster, and between-cluster dispersions
    T = compute_overall_dispersion(u, x, z, M, m)
    J = compute_within_cluster_dispersion(u, x, y, M, m)
    B = compute_between_cluster_dispersion(u, y, z, M, m)
    
    # Partition interpretation indices
    R = B / T  # Overall heterogeneity index
    
    # Variable-specific indices
    COR_j = np.zeros(x.shape[1])
    CTR_j = np.zeros(x.shape[1])
    for j in range(x.shape[1]):
        T_j = compute_overall_dispersion([u[j]], x[:, j:j+1], z[j:j+1], M[:, j:j+1], m)
        B_j = compute_between_cluster_dispersion([u[j]], y[:, j:j+1], z[j:j+1], M[:, j:j+1], m)
        COR_j[j] = B_j / T_j
        CTR_j[j] = B_j / B
    
    # Cluster interpretation indices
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
    
    # Variable and cluster-specific indices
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
    
    # Return all indices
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
