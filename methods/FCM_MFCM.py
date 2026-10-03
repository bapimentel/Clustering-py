# A hybrid algorithm for fuzzy clustering based on global and local membership degree
# https://ieeexplore.ieee.org/abstract/document/9892394
# (vectorized / optimized -- the original relied on 3-4 nested pure-Python
# loops (with inner generator expressions) per update step. Every sum of the
# form "sum over vv,kk of (E_v_i_k / E_vv_i_kk)**expo" factors into
# E_v_i_k**expo times a per-object normalizer that is identical for every
# (v, k), which removes the innermost loops entirely.)

import numpy as np


def FCM_MFCM(data, centers, parM, eta):
    max_iteration = 100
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
    n_var = data.shape[1]
    D = []
    for i in range(n_var):
        diff = data[:, i, np.newaxis] - prototypes[np.newaxis, :, i]
        D.append(diff ** 2 + 1e-6)
    return D


def _delta_weights(memberships_pow, eta, n_var):
    # delta[i] = (1-eta)*M[i] + (eta/(n_var-1)) * (sum_total - M[i])
    sum_total = memberships_pow.sum(axis=0)
    coef = eta / (n_var - 1) if n_var > 1 else 0.0
    return (1.0 - eta) * memberships_pow + coef * (sum_total[np.newaxis, :, :] - memberships_pow)


def update_membership(distances, parM, eta):
    n_var = len(distances)
    Dstack = np.stack(distances)  # (n_var, n_obj, n_prot)
    sum_total = Dstack.sum(axis=0)
    coef = eta / (n_var - 1) if n_var > 1 else 0.0
    E = (1.0 - eta) * Dstack + coef * (sum_total[np.newaxis, :, :] - Dstack)

    expo = 1.0 / (parM - 1.0)
    invE = E ** (-expo)
    Z = invE.sum(axis=(0, 2))  # (n_obj,)
    U = invE / Z[np.newaxis, :, np.newaxis]
    return [U[v] for v in range(n_var)]


def update_prototypes(data, memberships, parM, eta):
    n_obj, n_var = data.shape
    Um = np.stack(memberships) ** parM  # (n_var, n_obj, n_prot)
    delta = _delta_weights(Um, eta, n_var)  # (n_var, n_obj, n_prot)

    numerator = np.einsum('ijk,ji->ik', delta, data)  # (n_var, n_prot)
    denominator = delta.sum(axis=1)  # (n_var, n_prot)
    return (numerator / denominator).T  # (n_prot, n_var)


def update_criterion(memberships, distances, parM, eta):
    n_var = len(distances)
    Um = np.stack(memberships) ** parM
    Dstack = np.stack(distances)
    delta = _delta_weights(Um, eta, n_var)
    return np.sum(delta * Dstack)


def aggregate_matrix(memberships):
    return np.sum(np.stack(memberships), axis=0)


def compute_aij(memberships):
    Ustack = np.stack(memberships)  # (n_var, n_obj, n_prot)
    CS = Ustack.sum(axis=1)  # (n_var, n_prot)
    total = CS.sum(axis=0)  # (n_prot,)
    return (CS / total[np.newaxis, :]).T


def get_partition(memb):
    return np.argmax(memb, axis=1)
