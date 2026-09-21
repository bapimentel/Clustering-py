# Fuzzy C-means algorithm based on standard mahalanobis distances
# https://www.researchgate.net/profile/Hsiang-Chuan-Liu-2/publication/228407460_Fuzzy_C-means_algorithm_based_on_standard_mahalanobis_distances/links/564efdd908aefe619b112497/Fuzzy-C-means-algorithm-based-on-standard-mahalanobis-distances.pdf


import numpy as np

def FCM_CM(data, centers, parM=2, max_iter=100, tol=1e-5, seed=0):
    """
    FCM-CM: Fuzzy C-Means baseado em Common Mahalanobis Distance.
    Entradas:
        data    : ndarray (n_samples, n_features)
        centers : número de clusters (c) ou lista de índices
        parM    : fuzzifier m
    Saídas:
        result = [J, labels, U, count, 0]
    """
    np.random.seed(seed)
    data = np.asarray(data, dtype=float)
    n, p = data.shape

    if isinstance(centers, int):
        c = centers
    else:
        c = len(centers)

    m = parM

    # Inicialização da matriz de pertinências
    U = np.random.dirichlet(np.ones(c), size=n)

    for count in range(1, max_iter + 1):
        Ubefore = U.copy()

        # ===== Passo 1: protótipos =====
        um = U ** m
        denom = um.sum(axis=0)[:, None]
        L = (um.T @ data) / denom

        # ===== Passo 2: covariância fuzzy comum =====
        # Uma única matriz Sigma é compartilhada por todos os clusters.
        cov = np.zeros((p, p))
        total_weight = 0.0

        for k in range(c):
            diff = data - L[k]
            w = um[:, k][:, None]
            cov += (w * diff).T @ diff
            total_weight += w.sum()

        cov = cov / total_weight
        cov += np.eye(p) * 1e-6

        # ===== Passo 3: distâncias FCM-CM =====
        inv_cov = np.linalg.inv(cov)
        _, logdet_cov = np.linalg.slogdet(cov)

        dist = np.zeros((n, c))
        for k in range(c):
            diff = data - L[k]
            mahal = np.sum(diff @ inv_cov * diff, axis=1)

            # -ln|Sigma^-1| = +ln|Sigma|
            dist[:, k] = mahal + logdet_cov

        dist = np.clip(dist, 1e-12, None)

        # ===== Passo 4: atualizar pertinências =====
        tmp = (dist[:, :, None] / dist[:, None, :]) ** (1.0 / (m - 1.0))
        U = 1.0 / tmp.sum(axis=2)

        # ===== Critério objetivo =====
        J = np.sum((U ** m) * dist)

        # ===== Checar convergência =====
        if np.linalg.norm(U - Ubefore) < tol:
            break

    labels = np.argmax(U, axis=1)

    result = [J, labels, U, count, 0]
    return result
