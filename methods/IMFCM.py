# -*- coding: utf-8 -*-
"""
Created on Sat Feb  8 21:48:55 2025

@author: bappi
"""

import numpy as np


def IMFCM(data, centers, parM):
    maxIteration = 100
    J = np.iinfo(np.int32).max
    count = 0
    P = initialize_prototypes(data, centers)
    A = initialize_pesos(data, centers)
    Ubefore = 0
    Jbefore = J + 1.0
    
    while abs(Jbefore - J) > 0.0001 and count < maxIteration:
        count += 1
        D = update_distances(data, P, A)
        U = update_membership(D, parM)
        A = compute_aij(U)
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

def update_prototypes(data, memberships, parM):
    nObj = data.shape[0]
    nVar = data.shape[1]
    nProt = memberships[0].shape[1]
    P = np.zeros((nProt, nVar))
    
    for i in range(nVar):
        for k in range(nProt):
            s = 0
            ss = 0
            for j in range(nObj):
                delta = memberships[i][j, k] ** (parM + 0.0)
                obj = data[j, i]
                s += delta * obj
                ss += delta
            s = s / ss
            P[k, i] = s
    return P

def update_distances(data, prototypes, pesos):
    nObj = data.shape[0]
    nProt = prototypes.shape[0]
    nVar = data.shape[1]
    D = []
    
    for i in range(nVar):
        Dvar = np.zeros((nObj, nProt))
        for j in range(nObj):
            obj = data[j, i]
            for k in range(nProt):
                prot = prototypes[k, i]
                distance = (obj - prot) ** 2.0
                soma = 0.0
                for ii in range(nVar):
                    soma += (np.exp(1.0 - pesos[k, i] / pesos[k, ii])) * ((data[j, ii] - prototypes[k, ii]) ** 2.0)
                Dvar[j, k] = distance + soma
        D.append(Dvar)
    return D

def update_membership(distances, parM):
    nObj = distances[0].shape[0]
    nProt = distances[0].shape[1]
    nVar = len(distances)
    U = []
    
    for v in range(nVar):
        Uvar = np.zeros((nObj, nProt))
        for i in range(nObj):
            for k in range(nProt):
                d = distances[v][i, k]
                soma = 0
                for vv in range(nVar):
                    for kk in range(nProt):
                        dd = distances[vv][i, kk]
                        soma += ((d + 1e-7) / (dd + 1e-7)) ** (1.0 / (parM - 1.0))
                soma = soma ** (-1.0)
                Uvar[i, k] = soma
        U.append(Uvar)
    return U

def update_criterion(memberships, distances, parM):
    J = 0
    nObj = distances[0].shape[0]
    nProt = distances[0].shape[1]
    nVar = len(distances)
    
    for i in range(nVar):
        for j in range(nObj):
            for k in range(nProt):
                delta = memberships[i][j, k] ** (parM + 0.0)
                distance = distances[i][j, k]
                J += delta * distance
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
    nObj = memberships[0].shape[0]
    nProt = memberships[0].shape[1]
    nVar = len(memberships)
    M = np.ones((nProt, nVar))
    
    for j in range(nProt):
        for k in range(nVar):
            M[j, k] = np.sum(memberships[k][:, j])
            soma = 0
            for kk in range(nVar):
                soma += np.sum(memberships[kk][:, j])
            M[j, k] /= soma
    return M

def get_partition(memb):
    nObj = memb.shape[0]
    L = np.zeros(nObj, dtype=int)
    
    for i in range(nObj):
        L[i] = np.argmax(memb[i, :])
    return L
