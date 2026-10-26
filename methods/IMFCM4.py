import numpy as np

# IMFCM4: IMFCM2 com o prototipo que minimiza J (Proposicao 1 corrigida).
# Diferencas para IMFCM2.py: update_prototypes recebe os pesos A e pondera cada
# objeto por w_kij em vez de u_kij^m; o centroide global dos indices de
# interpretacao (compute_overall_centroid) usa os mesmos pesos w_kij.


def IMFCM4(data, centers, parM, parAlpha=1.0):
    maxIteration = 100
    J = np.iinfo(np.int32).max
    count = 0
    P = initialize_prototypes(data, centers)
    A = initialize_pesos(data, centers)
    Ubefore = 0
    Jbefore = J + 1.0

    while abs(Jbefore - J) > 0.0001 and count < maxIteration:
        count += 1
        D = update_distances(data, P, A, parAlpha)
        U = update_membership(D, parM)
        A = compute_aij(U)
        P = update_prototypes(data, U, A, parM)
        Jbefore = J
        J = update_criterion(U, D, parM)
        Ubefore = U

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
    return np.ones((nProt, nVar))


def prototype_weights(memberships, pesos, parM):
    # w_kij = u_kij^m + sum_s u_kis^m exp(1 - a_is/a_ij): coeficiente de
    # (x_kj - y_ij)^2 em J. O quadrado aparece no termo da propria variavel j e
    # no termo l = j da soma interna de todas as variaveis s do cluster i.
    Um = np.stack(memberships) ** parM                       # (nVar, nObj, nProt)
    E = np.exp(1.0 - pesos[:, :, None] / pesos[:, None, :])  # E[i, s, j] = exp(1 - a_is/a_ij)
    return Um + np.einsum('ski,isj->jki', Um, E)             # (nVar, nObj, nProt)


def update_prototypes(data, memberships, pesos, parM):
    # y_ij = sum_k w_kij x_kj / sum_k w_kij
    W = prototype_weights(memberships, pesos, parM)
    numerator = np.einsum('jki,kj->ij', W, data)
    denominator = W.sum(axis=1).T
    return numerator / denominator


def update_distances(data, prototypes, pesos, parAlpha):
    nObj = data.shape[0]
    nProt = prototypes.shape[0]
    nVar = data.shape[1]

    D = np.zeros((nVar, nObj, nProt))
    weight_factors = np.exp(1.0 - pesos[:, :, np.newaxis] / pesos[:, np.newaxis, :])

    for i in range(nVar):
        diff = data[:, i, np.newaxis] - prototypes[np.newaxis, :, i]
        distance = diff ** 2.0
        weighted_sum = np.sum(weight_factors[:, i, :] * (data[:, np.newaxis, :] - prototypes[np.newaxis, :, :]) ** 2.0, axis=2)
        D[i] = (1.0 / parAlpha) * distance + parAlpha * weighted_sum

    return D


def update_membership(distances, parM):
    # See MFCM.py: the double sum over (vv,kk) factors into a per-object
    # normalizer S[i] independent of (v,k), removing the per-object loop.
    exponent = 1.0 / (parM - 1.0)
    eps = 1e-7

    Dstack = np.stack(distances) + eps  # (nVar, nObj, nProt)
    invD = Dstack ** (-exponent)
    S = invD.sum(axis=(0, 2))  # (nObj,)

    U = invD / S[np.newaxis, :, np.newaxis]
    return [U[v] for v in range(U.shape[0])]


def update_criterion(memberships, distances, parM):
    J = 0
    nVar = len(distances)
    for i in range(nVar):
        J += np.sum((memberships[i] ** parM) * distances[i])
    return J


def aggregate_matrix(memberships, M):
    Ustack = np.stack(memberships)  # (nVar, nObj, nProt)
    numerator = np.einsum('ki,ijk->jk', M, Ustack)  # (nObj, nProt)
    soma0 = numerator.sum(axis=1, keepdims=True)
    return numerator / soma0


def compute_aij(memberships):
    nVar = len(memberships)
    p = 2.0 / (nVar - 1.0)
    Ustack = np.stack(memberships) ** p  # (nVar, nObj, nProt)
    CS = Ustack.sum(axis=1)  # (nVar, nProt)
    total = CS.sum(axis=0)  # (nProt,)
    return (CS / total[np.newaxis, :]).T


def get_partition(memb):
    return np.argmax(memb, axis=1)


#######################################################################
# INTERPRETATION - formulas fornecidas (sem usar as equacoes do PDF)
# Igual a IMFCM2.py, exceto compute_overall_centroid.
#######################################################################


def compute_overall_centroid(u, x, m):
    # z_j = sum_i sum_k w_kij x_kj / sum_i sum_k w_kij: em T, o coeficiente de
    # (x_kj - z_j)^2 e sum_i w_kij, entao este z minimiza T.
    x = np.asarray(x, dtype=float)
    U = np.asarray(u, dtype=float)
    p = x.shape[1]
    if U.ndim != 3 or U.shape[0] != p or U.shape[1] != x.shape[0]:
        raise ValueError("As pertinencias devem ter formato (nVar, nObj, nProt).")

    W = prototype_weights(U, compute_aij(U), m)
    masses = W.sum(axis=(1, 2))
    if np.any(masses <= 0):
        raise ValueError("O centroide nao esta definido para uma variavel sem massa.")

    return np.einsum('jki,kj->j', W, x) / masses


def _interpretation_ssq(u, x, y, m):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    U = np.asarray(u, dtype=float)

    if x.ndim != 2 or y.ndim != 2 or U.ndim != 3:
        raise ValueError("x, y e as pertinencias devem ser arrays com 2, 2 e 3 dimensoes.")

    n, p = x.shape
    c = y.shape[0]
    if y.shape != (c, p) or U.shape != (p, n, c):
        raise ValueError(f"Dimensoes incompativeis: x={x.shape}, y={y.shape}, U={U.shape}.")
    if m <= 1:
        raise ValueError("O parametro de fuzzificacao m deve ser maior que 1.")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("Os dados e prototipos precisam ser finitos.")
    if not np.all(np.isfinite(U)) or np.any(U < 0):
        raise ValueError("As pertinencias precisam ser finitas e nao negativas.")

    A = np.asarray(compute_aij(u), dtype=float)
    if A.shape != (c, p) or not np.all(np.isfinite(A)) or np.any(A <= 0):
        raise ValueError("Os pesos a_ij devem ser finitos e estritamente positivos.")

    z = compute_overall_centroid(u, x, m)

    # E[i,j,l] = exp(1 - a_ij/a_il), sem recorte para uma variavel.
    E = np.exp(1.0 - A[:, :, None] / A[:, None, :])

    # U[k,i,j] = u[k,i,j]^m na notacao do texto anexado.
    W = np.transpose(U ** m, (1, 2, 0))

    # T_ij: somatorio em k das distancias ao centroide global.
    delta_T = (x - z[None, :]) ** 2                  # (n,p)
    cross_T = np.einsum('ijl,kl->kij', E, delta_T)    # (n,c,p)
    T_ij = np.sum(W * (delta_T[:, None, :] + cross_T), axis=0)

    # J_ij: somatorio em k das distancias aos prototipos.
    delta_J = (x[:, None, :] - y[None, :, :]) ** 2   # (n,c,p)
    cross_J = np.einsum('ijl,kil->kij', E, delta_J)  # (n,c,p)
    J_ij = np.sum(W * (delta_J + cross_J), axis=0)

    # B_ij: distancia prototipo-centroide independente de k.
    delta_B = (y - z[None, :]) ** 2                  # (c,p)
    cross_B = np.einsum('ijl,il->ij', E, delta_B)    # (c,p)
    B_ij = W.sum(axis=0) * (delta_B + cross_B)

    return T_ij, J_ij, B_ij


def _ratio(numerator, denominator):
    a, b = np.broadcast_arrays(
        np.asarray(numerator, dtype=float),
        np.asarray(denominator, dtype=float)
    )
    return np.divide(a, b,
                     out=np.full(a.shape, np.nan, dtype=float),
                     where=np.abs(b) > 1e-15)


def compute_interpretation_indices(u, x, y, m):
    T_ij, J_ij, B_ij = _interpretation_ssq(u, x, y, m)

    T_i, J_i, B_i = T_ij.sum(axis=1), J_ij.sum(axis=1), B_ij.sum(axis=1)
    T_j, B_j = T_ij.sum(axis=0), B_ij.sum(axis=0)
    T, J, B = T_i.sum(), J_i.sum(), B_i.sum()

    return {
        'R': float(_ratio(B, T)),
        'COR_j': _ratio(B_j, T_j),
        'CTR_j': _ratio(B_j, B),
        'T_rel': _ratio(T_i, T),
        'J_rel': _ratio(J_i, J),
        'B_rel': _ratio(B_i, B),
        'COR_ij': _ratio(B_ij, T_j[None, :]),
        'CTR_ij': _ratio(B_ij, B_i[:, None]),
        'CE_ij': _ratio(B_ij, B),
    }


def validate_interpretation_indices(u, x, y, m, atol=1e-9):
    T_ij, J_ij, B_ij = _interpretation_ssq(u, x, y, m)
    result = compute_interpretation_indices(u, x, y, m)
    T, J, B = T_ij.sum(), J_ij.sum(), B_ij.sum()

    if min(T, J, B) <= 0:
        raise ValueError("Os indices relativos exigem T, J e B positivos.")

    identities = {
        'sum_T_rel': result['T_rel'].sum(),
        'sum_J_rel': result['J_rel'].sum(),
        'sum_B_rel': result['B_rel'].sum(),
        'sum_CTR_j': result['CTR_j'].sum(),
        'sum_CE_ij': result['CE_ij'].sum(),
    }
    for name, value in identities.items():
        if not np.isclose(value, 1.0, atol=atol, rtol=atol):
            raise AssertionError(f"{name} = {value} (esperado 1).")

    if not np.allclose(result['CTR_ij'].sum(axis=1), 1.0, atol=atol, rtol=atol):
        raise AssertionError("As linhas de CTR_ij devem somar 1.")
    if not np.allclose(result['CE_ij'].sum(axis=1), result['B_rel'], atol=atol, rtol=atol):
        raise AssertionError("Soma das linhas de CE_ij difere de B_rel.")
    if not np.allclose(result['COR_ij'].sum(axis=0), result['COR_j'], atol=atol, rtol=atol):
        raise AssertionError("Soma de COR_ij por variavel difere de COR_j.")

    # Com o prototipo de update_prototypes, T = J + B vale para qualquer centroide z,
    # desde que y seja calculado com as mesmas pertinencias e pesos usados aqui.
    # Registra-se o residuo: NAO se corrige os valores artificialmente.
    return {
        'normalizacoes': identities,
        'T': float(T),
        'J': float(J),
        'B': float(B),
        'T_menos_J_menos_B': float(T - (J + B)),
        'erro_relativo_decomposicao': float(abs(T - J - B) / max(abs(T), 1e-15)),
        'residuo_maximo_por_cluster_variavel': float(np.max(np.abs(T_ij - J_ij - B_ij))),
    }
