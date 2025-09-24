# # ============================================================
# # Proposto Iterativo: MFCM com métrica de Mahalanobis + Fisher
# # ============================================================

# import numpy as np
# from timeit import default_timer as timer


# # -----------------------------
# # Regularização da covariância
# # -----------------------------
# def _regularize_cov(S, lam):
#     p = S.shape[0]
#     return (1 - lam) * S + lam * np.eye(p)


# # -----------------------------
# # Direção de Fisher
# # -----------------------------
# def _fisher_direction(X, U, C, m=2.0, eps=1e-6):
#     n, p = X.shape
#     c = C.shape[0]
#     Um = U**m
#     w = Um.sum(axis=0)
#     mu = X.mean(axis=0)

#     # Dispersão entre classes
#     Sb = np.zeros((p, p))
#     for i in range(c):
#         d = (C[i] - mu).reshape(-1, 1)
#         Sb += w[i] * (d @ d.T)

#     # Dispersão intra-classe
#     Sw = np.zeros((p, p))
#     for i in range(c):
#         Xm = X - C[i]
#         Wi = Um[:, i][:, None]
#         Si = (Xm * Wi).T @ Xm / (Wi.sum() + 1e-12)
#         Sw += Si

#     # Regularização
#     Sw += eps * np.trace(Sw) / (p + 1e-12) * np.eye(p)

#     # Vetor discriminante
#     vals, vecs = np.linalg.eig(np.linalg.pinv(Sw) @ Sb)
#     v = vecs[:, np.argmax(vals.real)].real
#     v /= (np.linalg.norm(v) + 1e-12)

#     fisher = (v @ Sb @ v) / (v @ Sw @ v + 1e-12)
#     return v, fisher


# # -----------------------------
# # MFCM com Mahalanobis + init
# # -----------------------------
# def fcm_mahalanobis_with_init(X, U_init, m=2.0, lam=0.25,
#                                max_iter=50, tol=1e-6):
#     U = U_init.copy()
#     n, p = X.shape
#     c = U.shape[1]

#     for _ in range(max_iter):
#         Um = U**m
#         C = (Um.T @ X) / (Um.sum(axis=0)[:, None] + 1e-12)

#         covs = []
#         for i in range(c):
#             Xm = X - C[i]
#             Si = (Um[:, i][:, None] * Xm).T @ Xm / (Um[:, i].sum() + 1e-12)
#             Si = _regularize_cov(Si, lam)
#             covs.append(Si)

#         # Distâncias de Mahalanobis
#         D = np.empty((n, c))
#         for i in range(c):
#             invSi = np.linalg.inv(covs[i])
#             Xm = X - C[i]
#             D[:, i] = np.sum(Xm @ invSi * Xm, axis=1)

#         D = np.clip(D, 1e-12, None)

#         # Atualização da matriz de pertinência
#         num = D[:, :, None]
#         den = D[:, None, :]
#         U_new = 1.0 / np.sum((num / den) ** (1.0 / (m - 1.0)), axis=2)

#         # Critério de parada
#         if np.linalg.norm(U_new - U) < tol:
#             U = U_new
#             break

#         U = U_new

#     return U, C, covs


# # -----------------------------
# # Função principal (padrão FCM)
# # -----------------------------
# def FCM_MahalanobisFisher(data, centers, parM,
#                       lam=0.1, beta=1,
#                       max_outer=20, inner_iters=40,
#                       tol=1e-6, seed=0):
#     start = timer()
#     rng = np.random.default_rng(seed)
#     n, p = data.shape
#     c = len(centers)

#     # Inicialização U
#     U = rng.dirichlet(np.ones(c), size=n)

#     # Direção inicial de Fisher
#     v, _ = _fisher_direction(data, U, data[centers, :], m=parM)
#     L_prev = np.inf
#     count = 0

#     for it in range(max_outer):
#         count += 1

#         # Passo MFCM-Mahalanobis
#         U, C, covs = fcm_mahalanobis_with_init(
#             data, U, m=parM, lam=lam,
#             max_iter=inner_iters, tol=tol
#         )

#         # Direção de Fisher
#         v, fisher_val = _fisher_direction(data, U, C, m=parM)

#         # Critério combinado
#         J = np.sum(U**parM) - beta * fisher_val

#         # Verificar convergência
#         if abs(L_prev - J) < tol:
#             break
#         L_prev = J

#     labels = np.argmax(U, axis=1)

#     end = timer()
#     result = [J, labels.tolist(), U, count, end - start]
#     return result







import numpy as np
from timeit import default_timer as timer

# ------------------------------------------------------------
# Utilidades numéricas
# ------------------------------------------------------------
def _as_num_clusters(centers):
    """Converte 'centers' para o número de clusters c."""
    if isinstance(centers, int):
        return centers
    try:
        return len(centers)
    except Exception:
        raise ValueError("centers deve ser um inteiro (número de clusters) "
                         "ou uma sequência de índices dos centróides iniciais.")

def _regularize_cov(S, lam=1e-6):
    """Regulariza matriz de covariância S para estabilidade numérica (PSD)."""
    p = S.shape[0]
    return S + lam * np.trace(S) / (p + 1e-12) * np.eye(p)

def _mahal_distances(X, C, covs):
    """
    Distâncias quadráticas de Mahalanobis de cada ponto a cada cluster.
    Retorna D com shape (n, c) onde D[k,i] = (x_k - C_i)^T Σ_i^{-1} (x_k - C_i).
    """
    n, _ = X.shape
    c = C.shape[0]
    D = np.empty((n, c))
    for i in range(c):
        Xm = X - C[i]
        invSi = np.linalg.inv(covs[i])
        D[:, i] = np.sum(Xm @ invSi * Xm, axis=1)
    return np.clip(D, 1e-12, None)

def _update_U_from_D(D, m):
    """Atualiza U a partir das distâncias D usando a regra padrão do FCM."""
    num = D[:, :, None]
    den = D[:, None, :]
    U = 1.0 / np.sum((num / den) ** (1.0 / (m - 1.0)), axis=2)
    return U


# ------------------------------------------------------------
# Blocos Fisher par-a-par (com pesos fuzzy u^m)
# ------------------------------------------------------------
def _pair_scatter_mats(X, U, C, i, j, m=2.0, eps=1e-6):
    """
    Constrói S_b^{(ij)} e S_w^{(ij)} (ponderados por u^m) para o par (i,j).
    Retorna (Sb, Sw_reg), com Sw regularizada para estabilidade.
    """
    Um = U ** m
    mu_ij = 0.5 * (C[i] + C[j])
    n_i = Um[:, i].sum()
    n_j = Um[:, j].sum()

    # Between (entre classes)
    di = (C[i] - mu_ij).reshape(-1, 1)
    dj = (C[j] - mu_ij).reshape(-1, 1)
    Sb = n_i * (di @ di.T) + n_j * (dj @ dj.T)

    # Within (intra classes)
    Xm_i = X - C[i]
    Xm_j = X - C[j]
    Sw = (Um[:, i][:, None] * Xm_i).T @ Xm_i + (Um[:, j][:, None] * Xm_j).T @ Xm_j
    Sw = _regularize_cov(Sw, eps)
    return Sb, Sw

def _pair_fisher_ratio(X, U, C, i, j, m=2.0, eps=1e-6):
    """
    Calcula a razão de Fisher ótima para o par (i,j):
        R_ij = max_{||v||=1} (v^T Sb v) / (v^T Sw v)
    Retorna (v_ij, R_ij).
    """
    Sb, Sw = _pair_scatter_mats(X, U, C, i, j, m=m, eps=eps)
    # v* é o autovetor dominante de pinv(Sw) @ Sb
    vals, vecs = np.linalg.eig(np.linalg.pinv(Sw) @ Sb)
    v = vecs[:, np.argmax(vals.real)].real
    v /= (np.linalg.norm(v) + 1e-12)
    R = (v @ Sb @ v) / (v @ Sw @ v + 1e-12)
    return v, R


# ------------------------------------------------------------
# Passo MFCM (Mahalanobis) com U inicial
# ------------------------------------------------------------
def _mfcm_mahalanobis_inner(X, U_init, m=2.0, lam=0.1, max_iter=40, tol=1e-6):
    """
    Executa iterações internas do MFCM-Mahalanobis, partindo de U_init.
    Retorna (U, C, covs).
    """
    U = U_init.copy()
    n, p = X.shape
    c = U.shape[1]

    for _ in range(max_iter):
        Um = U ** m
        C = (Um.T @ X) / (Um.sum(axis=0)[:, None] + 1e-12)

        covs = []
        for i in range(c):
            Xm = X - C[i]
            Si = (Um[:, i][:, None] * Xm).T @ Xm / (Um[:, i].sum() + 1e-12)
            Si = (1.0 - lam) * Si + lam * np.eye(p)  # regularização tipo ridge
            covs.append(Si)

        D = _mahal_distances(X, C, covs)
        U_new = _update_U_from_D(D, m)

        if np.linalg.norm(U_new - U) < tol:
            U = U_new
            break
        U = U_new

    return U, C, covs


# ------------------------------------------------------------
# Critério total (Mahalanobis - beta * soma das razões de Fisher por pares)
# ------------------------------------------------------------
def _objective_pairwise(X, U, C, covs, m=2.0, beta=0.3):
    """
    Calcula:
      J = sum_{i,k} u_{ki}^m d_Mah^2  -  beta * sum_{i<j} R_ij
    onde R_ij é a razão de Fisher ótima no par (i,j).
    Retorna (J_total, J_mahal, J_fisher_sum).
    """
    # Mahalanobis
    D = _mahal_distances(X, C, covs)
    J_mahal = np.sum((U ** m) * D)

    # Soma das razões de Fisher por pares
    c = C.shape[0]
    J_fisher_sum = 0.0
    for i in range(c):
        for j in range(i + 1, c):
            _, R_ij = _pair_fisher_ratio(X, U, C, i, j, m=m)
            J_fisher_sum += R_ij

    J_total = J_mahal - beta * J_fisher_sum
    return J_total, J_mahal, J_fisher_sum


# ------------------------------------------------------------
# Método principal (interface padrão do seu pipeline)
# ------------------------------------------------------------
def FCM_MahalanobisFisher(data, centers, parM,
                                   lam=0.1, beta=1,
                                   max_outer=15, inner_iters=30,
                                   tol=1e-5, seed=0, verbose=False):
    """
    Proposto Par-a-Par: alterna MFCM-Mahalanobis e cálculo da soma das razões de Fisher por pares.

    Entradas:
        data       : ndarray (n, p)
        centers    : int (n_clusters) ou lista/array de índices (tamanho c)
        parM       : fuzzifier m (>1)
        lam        : regularização das covariâncias (0..1) no passo Mahalanobis
        beta       : peso da soma das razões de Fisher por pares no critério
        max_outer  : iterações externas (alternância critério)
        inner_iters: iterações internas do MFCM
        tol        : tolerância para parada (critério total)
        seed       : semente RNG
        verbose    : imprime progresso se True

    Saída (lista):
        [J, L, Ubefore, count, elapsed]
    """
    start = timer()
    rng = np.random.default_rng(seed)
    X = np.asarray(data, dtype=float)
    n, p = X.shape

    # número de clusters
    c = _as_num_clusters(centers)

    # inicia U (dirichlet por linha)
    U = rng.dirichlet(np.ones(c), size=n)
    J_prev = np.inf
    count = 0
    Ubefore = U.copy()  # para retornar a última U do passo Mahalanobis

    for it in range(max_outer):
        count += 1

        # Passo interno: MFCM-Mahalanobis (atualiza U, C, covs)
        U, C, covs = _mfcm_mahalanobis_inner(X, U, m=parM, lam=lam,
                                             max_iter=inner_iters, tol=tol)
        Ubefore = U.copy()

        # Critério total com razões de Fisher por pares (ótimas por par)
        J_total, J_mah, J_fish_sum = _objective_pairwise(X, U, C, covs, m=parM, beta=beta)
        

        if verbose:
            print(f"[Iter {it+1:02d}] J={J_total:.6f}  (Mah={J_mah:.6f}  FisherSum={J_fish_sum:.6f})")

        # Parada por variação do critério
        if abs(J_prev - J_total) < tol:
            break
        J_prev = J_total

    # Rótulos duros a partir de U
    labels = np.argmax(U, axis=1)

    elapsed = timer() - start
    result = [float(J_total), labels.tolist(), Ubefore, int(count), float(elapsed)]
    return result


