# Partitional fuzzy clustering methods based on adaptive quadratic distances
# https://www.sciencedirect.com/science/article/abs/pii/S0165011406002557


import numpy as np



def FCM_D(data, centers, parM):
    
    maxIteration = 150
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
    nProt = len(centers)
    nVar = data.shape[1]
    W = np.ones((nProt, nVar))
    return W

def update_prototypes(data, memberships, parM):
    nObj, nVar = data.shape
    nProt = memberships.shape[1]    
    # Eleva os valores de pertinência à potência parM
    delta = np.power(memberships, parM)  # Shape: (nObj, nProt)    
    # Calcula o numerador e o denominador de forma vetorizada
    numerador = np.dot(delta.T, data)  # Shape: (nProt, nVar)
    denominador = np.sum(delta, axis=0)[:, np.newaxis]  # Shape: (nProt, 1)    
    # Calcula os protótipos
    P = numerador / denominador  # Shape: (nProt, nVar)    
    return P

def update_weights(data, prototypes, memberships, parM):
    nObj, nVar = data.shape
    nProt = prototypes.shape[0]    
    # Eleva os valores de pertinência à potência parM
    u = np.power(memberships, parM)  # Shape: (nObj, nProt)    
    # Calcula as diferenças entre os dados e os protótipos
    diff = data[:, np.newaxis, :] - prototypes[np.newaxis, :, :]  # Shape: (nObj, nProt, nVar)    
    # Calcula o numerador (produto das somas)
    soma = np.sum(u[:, :, np.newaxis] * np.square(diff), axis=0)  # Shape: (nProt, nVar)
    product = np.prod(soma, axis=1, keepdims=True)  # Shape: (nProt, 1)    
    # Calcula os pesos
    W = (product ** (1.0 / nVar)) / soma  # Shape: (nProt, nVar)
    
    return W

def update_membership(data, prototypes, parM, weight):
    nObj = data.shape[0]
    nVar = data.shape[1]
    nProt = prototypes.shape[0]
    U = np.zeros((nObj, nProt))
    for i in range(nObj):
        for k in range(nProt):
            d = np.sum(weight[k, :] * (data[i, :] - prototypes[k, :])**2)
            soma = 0
            for kk in range(nProt):
                dd = np.sum(weight[kk, :] * (data[i, :] - prototypes[kk, :])**2)
                soma += ((d + 1e-7) / (dd + 1e-7))**(1.0 / (parM - 1.0))
            U[i, k] = soma**-1
    return U



def update_criterion(memberships, data, weight, prototypes, parM):
    nObj, nVar = data.shape
    nProt = memberships.shape[1]    
    # Eleva os valores de pertinência à potência parM
    delta = np.power(memberships, parM)  # Shape: (nObj, nProt)    
    # Calcula as diferenças entre os dados e os protótipos
    diff = data[:, np.newaxis, :] - prototypes[np.newaxis, :, :]  # Shape: (nObj, nProt, nVar)    
    # Calcula as distâncias ponderadas
    weighted_distances = np.sum(weight[np.newaxis, :, :] * np.square(diff), axis=2)  # Shape: (nObj, nProt)    
    # Calcula o critério J
    J = np.sum(delta * weighted_distances)
    
    return J

def get_partition(memberships):
    nObj = memberships.shape[0]
    L = np.argmax(memberships, axis=1)
    return L
