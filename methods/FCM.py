# FCM: The fuzzy c-means clustering algorithm (vectorized / optimized)
# https://www.sciencedirect.com/science/article/abs/pii/0098300484900207

import numpy as np
from timeit import default_timer as timer


def FCM(data, centers, parM):

  start = timer()

  maxIteration = 100
  J = 1000

  count = 0

  P = initializePrototypes(data, centers)

  Ubefore = 0
  Jbefore = J + 1.0

  while abs(Jbefore - J) > 0.0001 and count < maxIteration:

    count += 1

    D = updateDistances(data, P)
    U = updateMembership(D, parM)
    P = updatePrototypes(data, U, parM)

    Jbefore = J
    J = updateCriterion(U, D, parM)

    Ubefore = U

  L = getPartition(Ubefore)

  end = timer()

  result = [J, L, Ubefore, count, end - start]
  return result


def initializePrototypes(data, centers):
  return np.asarray(data)[np.asarray(centers), :].astype('float64')


def updatePrototypes(data, memberships, parM):
    delta = np.power(memberships, parM)  # Shape: (nObj, nProt)
    numerator = delta.T @ data  # Shape: (nProt, nVar)
    denominator = np.sum(delta, axis=0)[:, np.newaxis]  # Shape: (nProt, 1)
    return numerator / denominator


def updateDistances(data, prototypes):
    nObj = data.shape[0]
    nProt = prototypes.shape[0]
    D = np.zeros((nObj, nProt), dtype=np.float64)
    for k in range(nProt):
        diff = data - prototypes[k, :]
        D[:, k] = np.einsum('ij,ij->i', diff, diff)
    return D


def updateMembership(distances, parM):
    epsilon = 1e-7
    D = distances + epsilon
    expo = 1.0 / (parM - 1.0)
    # ratio[i,k,kk] = (D[i,k]/D[i,kk])**expo ; total[i,k] = sum_kk ratio[i,k,kk]
    invD = D ** (-expo)
    total = invD.sum(axis=1, keepdims=True) * (D ** expo)
    U = 1.0 / total
    return U


def updateCriterion(memberships, distances, parM):
    delta = np.power(memberships, parM)
    return np.sum(delta * distances)


def getPartition(memberships):
    return (np.argmax(memberships, axis=1) + 1).tolist()
