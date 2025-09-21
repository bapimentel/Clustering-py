# ============================================================
# Proposto Iterativo: MFCM com métrica de Mahalanobis + Fisher
# ============================================================

import numpy as np
from timeit import default_timer as timer


# -----------------------------
# Regularização da covariância
# -----------------------------
def _regularize_cov(S, lam):
    p = S.shape[0]
    return (1 - lam) * S + lam * np.eye(p)


# -----------------------------
# Direção de Fisher
# -----------------------------
def _fisher_direction(X, U, C, m=2.0, eps=1e-6):
    n, p = X.shape
    c = C.shape[0]
    Um = U**m
    w = Um.sum(axis=0)
    mu = X.mean(axis=0)

    # Dispersão entre classes
    Sb = np.zeros((p, p))
    for i in range(c):
        d = (C[i] - mu).reshape(-1, 1)
        Sb += w[i] * (d @ d.T)

    # Dispersão intra-classe
    Sw = np.zeros((p, p))
    for i in range(c):
        Xm = X - C[i]
        Wi = Um[:, i][:, None]
        Si = (Xm * Wi).T @ Xm / (Wi.sum() + 1e-12)
        Sw += Si

    # Regularização
    Sw += eps * np.trace(Sw) / (p + 1e-12) * np.eye(p)

    # Vetor discriminante
    vals, vecs = np.linalg.eig(np.linalg.pinv(Sw) @ Sb)
    v = vecs[:, np.argmax(vals.real)].real
    v /= (np.linalg.norm(v) + 1e-12)

    fisher = (v @ Sb @ v) / (v @ Sw @ v + 1e-12)
    return v, fisher


# -----------------------------
# MFCM com Mahalanobis + init
# -----------------------------
def mfcm_mahalanobis_with_init(X, U_init, m=2.0, lam=0.25,
                               max_iter=50, tol=1e-6):
    U = U_init.copy()
    n, p = X.shape
    c = U.shape[1]

    for _ in range(max_iter):
        Um = U**m
        C = (Um.T @ X) / (Um.sum(axis=0)[:, None] + 1e-12)

        covs = []
        for i in range(c):
            Xm = X - C[i]
            Si = (Um[:, i][:, None] * Xm).T @ Xm / (Um[:, i].sum() + 1e-12)
            Si = _regularize_cov(Si, lam)
            covs.append(Si)

        # Distâncias de Mahalanobis
        D = np.empty((n, c))
        for i in range(c):
            invSi = np.linalg.inv(covs[i])
            Xm = X - C[i]
            D[:, i] = np.sum(Xm @ invSi * Xm, axis=1)

        D = np.clip(D, 1e-12, None)

        # Atualização da matriz de pertinência
        num = D[:, :, None]
        den = D[:, None, :]
        U_new = 1.0 / np.sum((num / den) ** (1.0 / (m - 1.0)), axis=2)

        # Critério de parada
        if np.linalg.norm(U_new - U) < tol:
            U = U_new
            break

        U = U_new

    return U, C, covs


# -----------------------------
# Função principal (padrão FCM)
# -----------------------------
def FCM_MahalanobisFisher(data, centers, parM,
                      lam=0.1, beta=1,
                      max_outer=20, inner_iters=40,
                      tol=1e-6, seed=0):
    start = timer()
    rng = np.random.default_rng(seed)
    n, p = data.shape
    c = len(centers)

    # Inicialização U
    U = rng.dirichlet(np.ones(c), size=n)

    # Direção inicial de Fisher
    v, _ = _fisher_direction(data, U, data[centers, :], m=parM)
    L_prev = np.inf
    count = 0

    for it in range(max_outer):
        count += 1

        # Passo MFCM-Mahalanobis
        U, C, covs = mfcm_mahalanobis_with_init(
            data, U, m=parM, lam=lam,
            max_iter=inner_iters, tol=tol
        )

        # Direção de Fisher
        v, fisher_val = _fisher_direction(data, U, C, m=parM)

        # Critério combinado
        J = np.sum(U**parM) - beta * fisher_val

        # Verificar convergência
        if abs(L_prev - J) < tol:
            break
        L_prev = J

    labels = np.argmax(U, axis=1)

    end = timer()
    result = [J, labels.tolist(), U, count, end - start]
    return result
