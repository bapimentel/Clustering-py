# A hybrid algorithm for fuzzy clustering based on global and local membership degree
# https://ieeexplore.ieee.org/abstract/document/9892394


import numpy as np


def FCM_MFCM(data, centers, parM, eta):
    max_iteration = 150
    J = np.iinfo(np.int32).max
    count = 0
    P = initialize_prototypes(data, centers)
    Ubefore = None
    Jbefore = J + 1.0
    while abs(Jbefore - J) > 0.0001 and count < max_iteration:
        count += 1
        D = update_distances(data, P)
        U = update_membership(D, parM, eta)
        P = update_prototypes(data, U, parM, eta)
        Jbefore = J
        J = update_criterion(U, D, parM, eta)
        Ubefore = U
    M = compute_aij(Ubefore)
    memb = aggregate_matrix(Ubefore)
    L = get_partition(memb)
    result = [J, L, memb, count, 0]
    return result

def initialize_prototypes(data, centers):
    return data[centers, :].copy()

def update_distances(data, prototypes):
    n_obj, n_var = data.shape
    n_prot = prototypes.shape[0]
    D = []
    for i in range(n_var):
        Dvar = np.zeros((n_obj, n_prot))
        for j in range(n_obj):
            for k in range(n_prot):
                Dvar[j, k] = (data[j, i] - prototypes[k, i]) ** 2 + 1e-6
        D.append(Dvar)
    return D

def update_membership(distances, parM, eta):
    n_obj, n_prot = distances[0].shape
    n_var = len(distances)
    U = []
    for v in range(n_var):
        Uvar = np.zeros((n_obj, n_prot))
        for i in range(n_obj):
            for k in range(n_prot):
                d = distances[v][i, k]
                s1 = sum((eta / (n_var - 1)) * distances[v1][i, k] for v1 in range(n_var) if v1 != v)
                soma = sum((((1 - eta) * (d + 1e-7) + s1) / ((1 - eta) * (distances[vv][i, kk] + 1e-7) + 
                          sum((eta / (n_var - 1)) * distances[v2][i, kk] for v2 in range(n_var) if v2 != vv)))
                          ** (1.0 / (parM - 1.0))
                          for vv in range(n_var) for kk in range(n_prot))
                Uvar[i, k] = soma ** -1.0
        U.append(Uvar)
    return U

def update_prototypes(data, memberships, parM, eta):
    n_obj, n_var = data.shape
    n_prot = memberships[0].shape[1]
    P = np.zeros((n_prot, n_var))
    for i in range(n_var):
        for k in range(n_prot):
            s, ss = 0, 0
            for j in range(n_obj):
                u = memberships[i][j, k]
                delta = (1 - eta) * (u ** parM)
                for ii in range(n_var):
                    if i != ii:
                        delta += (eta / (n_var - 1)) * (memberships[ii][j, k] ** parM)
                s += delta * data[j, i]
                ss += delta
            P[k, i] = s / ss
    return P

def update_criterion(memberships, distances, parM, eta):
    J = 0
    n_obj, n_prot = distances[0].shape
    n_var = len(distances)
    for i in range(n_var):
        for j in range(n_obj):
            for k in range(n_prot):
                u = memberships[i][j, k]
                d = distances[i][j, k]
                soma = (1 - eta) * (u ** parM)
                for ii in range(n_var):
                    if i != ii:
                        soma += (eta / (n_var - 1)) * (memberships[ii][j, k] ** parM)
                J += soma * d
    return J

def aggregate_matrix(memberships):
    return sum(memberships)

def compute_aij(memberships):
    n_prot = memberships[0].shape[1]
    n_var = len(memberships)
    M = np.ones((n_prot, n_var))
    for j in range(n_prot):
        for k in range(n_var):
            M[j, k] = np.sum(memberships[k][:, j])
            soma = sum(np.sum(memberships[kk][:, j]) for kk in range(n_var))
            M[j, k] /= soma
    return M

def get_partition(memb):
    return np.argmax(memb, axis=1)


