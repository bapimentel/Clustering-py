# Partitional fuzzy clustering methods based on adaptive quadratic distances
# https://www.sciencedirect.com/science/article/abs/pii/S0165011406002557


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
    P = np.array([data[c] for c in centers])
    return P

def initialize_weights(data, centers):
    nVar = data.shape[1]
    return np.ones(nVar)

def update_prototypes(data, memberships, parM):
    nProt = memberships.shape[1]
    P = np.zeros((nProt, data.shape[1]))
    
    for k in range(nProt):
        delta = memberships[:, k] ** parM
        P[k] = np.sum(delta[:, None] * data, axis=0) / np.sum(delta)
    
    return P

def update_weights(data, prototypes, memberships, parM):
    nProt, nVar = prototypes.shape
    W = np.ones((nVar,))
    
    for j in range(nVar):
        prod = 1.0
        denominator = 0
        
        for h in range(nVar):
            sum_val = 0
            for i in range(nProt):            
                sum_val += np.sum((memberships[:, i] ** parM) * (data[:, h] - prototypes[i, h]) ** 2)
            prod *= sum_val
            if j == h:
                denominator = sum_val
        
        prod **= (1.0 / nVar)
        W[j] = prod / (denominator + 1e-10)
    
    # W /= np.prod(W) ** (1.0 / nVar)  # Normalização para garantir que o produto de W seja 1
    
    return W

def update_membership(data, prototypes, parM, weight):
    nObj, nVar = data.shape
    nProt = prototypes.shape[0]
    U = np.zeros((nObj, nProt))    
    for i in range(nObj):
        for k in range(nProt):
            d = np.sum(weight * (data[i] - prototypes[k]) ** 2)
            soma = np.sum([(d + 1e-7) / (np.sum(weight * (data[i] - prototypes[kk]) ** 2) + 1e-7) ** (1.0 / (parM - 1.0)) for kk in range(nProt)])
            U[i, k] = soma ** -1
    
    return U

def update_criterion(memberships, data, weight, prototypes, parM):
    J = 0
    nProt = memberships.shape[1]
    
    for j in range(data.shape[0]):
        for k in range(nProt):
            delta = memberships[j, k] ** parM
            d = np.sum(weight * (data[j] - prototypes[k]) ** 2)
            J += delta * d
    
    return J

def get_partition(memberships):
    return np.argmax(memberships, axis=1)
