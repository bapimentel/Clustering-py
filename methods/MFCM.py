# A multivariate fuzzy c-means method
# https://www.sciencedirect.com/science/article/abs/pii/S1568494612005686


import numpy as np


def MFCM(data, centers, parM):
    max_iteration = 150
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
    nObj, nVar = data.shape
    nProt = memberships[0].shape[1]
    P = np.zeros((nProt, nVar))
    
    for i in range(nVar):
        for k in range(nProt):
            s = sum((memberships[i][:, k] ** parM) * data[:, i])
            ss = sum(memberships[i][:, k] ** parM)
            P[k, i] = s / ss
    
    return P

def update_distances(data, prototypes):
    nObj, nVar = data.shape
    nProt = prototypes.shape[0]
    D = []
    
    for i in range(nVar):
        Dvar = np.zeros((nObj, nProt))
        for j in range(nObj):
            for k in range(nProt):
                Dvar[j, k] = (data[j, i] - prototypes[k, i]) ** 2
        D.append(Dvar)
    
    return D

def update_membership(distances, parM):
    nObj, nProt = distances[0].shape
    nVar = len(distances)
    U = []
    
    for v in range(nVar):
        Uvar = np.zeros((nObj, nProt))
        for i in range(nObj):
            for k in range(nProt):
                d = distances[v][i, k]
                soma = sum(
                    ((d + 1e-7) / (distances[vv][i, kk] + 1e-7)) ** (1 / (parM - 1))
                    for vv in range(nVar) for kk in range(nProt)
                )
                Uvar[i, k] = soma ** -1
        U.append(Uvar)
    
    return U

def update_criterion(memberships, distances, parM):
    J = 0
    for i in range(len(distances)):
        J += sum((memberships[i][j, k] ** parM) * distances[i][j, k]
                 for j in range(distances[i].shape[0])
                 for k in range(distances[i].shape[1]))
    return J

def aggregate_matrix(memberships, M):
    nObj, nProt = memberships[0].shape
    nVar = len(memberships)
    memb = np.zeros((nObj, nProt))
    
    for j in range(nObj):
        soma0 = sum(sum(M[k, i] * memberships[i][j, k] for i in range(nVar)) for k in range(nProt))
        for k in range(nProt):
            memb[j, k] = sum(M[k, i] * memberships[i][j, k] for i in range(nVar)) / soma0
    
    return memb

def compute_Aij(memberships):
    nObj, nProt = memberships[0].shape
    nVar = len(memberships)
    M = np.ones((nProt, nVar))
    
    for j in range(nProt):
        for k in range(nVar):
            M[j, k] = sum(memberships[k][:, j]) / sum(sum(memberships[kk][:, j]) for kk in range(nVar))
    
    return M

def get_partition(memb):
    return np.argmax(memb, axis=1)
