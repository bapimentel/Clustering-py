# Fuzzy C-means clustering algorithms with weighted membership and distance
# https://www.worldscientific.com/doi/abs/10.1142/S0218488522500143


import numpy as np


def FCM_WD(data, centers, parM):
    maxIteration = 150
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
    nVar = data.shape[1]
    nProt = len(centers)
    P = np.zeros((nProt, nVar))
    for k in range(nProt):
        P[k, :] = data[centers[k], :]
    return P

def initialize_membership(data, centers):
    nObj = data.shape[0]
    nProt = len(centers)
    U = np.random.rand(nObj, nProt)
    return U

def initialize_weights(data, centers):
    nObj = data.shape[0]
    nProt = len(centers)
    W = np.ones((nObj, nProt))
    return W

def initialize_weights2(data, centers):
    nProt = len(centers)
    nVar = data.shape[1]
    W2 = np.ones((nProt, nVar))
    return W2

def update_prototypes(data, memberships, parM, weight):
    nObj = data.shape[0]
    nVar = data.shape[1]
    nProt = memberships.shape[1]
    P = np.zeros((nProt, nVar))
    
    for k in range(nProt):
        s = 0
        ss = 0
        for j in range(nObj):
            delta = (memberships[j, k] / (weight[j, k] + 1e-7))**parM
            obj = data[j, :]
            s += delta * obj
            ss += delta
        s /= ss
        P[k, :] = s
    return P

def update_weights(data, prototypes, memberships, parM, weight2):
    nObj = data.shape[0]
    nProt = prototypes.shape[0]
    nVar = data.shape[1]
    W = np.ones((nObj, nProt))
    
    for k in range(nObj):
        for i in range(nProt):
            u = memberships[k, i]**parM
            d = 0
            for j in range(nVar):
                d += weight2[i, j] * (data[k, j] - prototypes[i, j])**2.0
            soma = 0
            for j in range(nProt):
                u2 = memberships[k, j]**parM
                d2 = 0
                for jj in range(nVar):
                    d2 += weight2[j, jj] * (data[k, jj] - prototypes[j, jj])**2.0
                soma += ((u * d + 1e-7) / (u2 * d2 + 1e-7))**(-1.0 / (parM + 1.0))
            W[k, i] = soma**(-1.0)
    return W

def update_weights2(data, prototypes, memberships, parM, weight):
    nObj = data.shape[0]
    nProt = prototypes.shape[0]
    nVar = data.shape[1]
    W2 = np.ones((nProt, nVar))
    
    for i in range(nProt):
        for j in range(nVar):
            product = 1.0
            denominator = 0
            for h in range(nVar):
                soma = 0
                for k in range(nObj):
                    u = (memberships[k, i] / (weight[k, i] + 1e-7))**parM
                    soma += u * (data[k, h] - prototypes[i, h])**2.0
                product *= soma
                if j == h:
                    denominator = soma
            product = product**(1.0 / nVar)
            W2[i, j] = product / denominator
    return W2

def update_membership(data, prototypes, parM, weight, weight2):
    nObj = data.shape[0]
    nProt = prototypes.shape[0]
    nVar = data.shape[1]
    U = np.zeros((nObj, nProt))
    
    for i in range(nObj):
        for k in range(nProt):
            d = 0
            for j in range(nVar):
                d += weight2[k, j] * (data[i, j] - prototypes[k, j])**2.0
            soma = 0
            for kk in range(nProt):
                dd = 0
                for j in range(nVar):
                    dd += weight2[kk, j] * (data[i, j] - prototypes[kk, j])**2.0
                soma += ((d + 1e-7) / (dd + 1e-7))**(1.0 / (parM - 1.0)) * ((weight[i, kk] + 1e-7) / (weight[i, k] + 1e-7))**(parM / (parM - 1.0))
            soma = soma**(-1.0)
            U[i, k] = soma
    return U

def update_criterion(memberships, data, prototypes, parM, weight, weight2):
    J = 0
    nObj = data.shape[0]
    nProt = prototypes.shape[0]
    nVar = data.shape[1]
    
    for j in range(nObj):
        for k in range(nProt):
            delta = (memberships[j, k] / (weight[j, k] + 1e-7))**parM
            distance = 0
            for i in range(nVar):
                distance += weight2[k, i] * (data[j, i] - prototypes[k, i])**2.0
            J += delta * distance
    return J

def get_partition(memberships):
    nObj = memberships.shape[0]
    L = np.zeros(nObj, dtype=int)
    
    for i in range(nObj):
        L[i] = np.argmax(memberships[i, :])
    
    return L
