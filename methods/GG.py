# Fuzzy C-means algorithm based on standard mahalanobis distances
# https://www.researchgate.net/profile/Hsiang-Chuan-Liu-2/publication/228407460_Fuzzy_C-means_algorithm_based_on_standard_mahalanobis_distances/links/564efdd908aefe619b112497/Fuzzy-C-means-algorithm-based-on-standard-mahalanobis-distances.pdf


import numpy as np

def GG(data, centers, parM=2, max_iter=100, tol=1e-5, seed=0):
    """
    Gath-Geva (GG) fuzzy clustering.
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

        # ===== Passo 2: covariâncias fuzzy por cluster =====
        covs = []
        for k in range(c):
            diff = data - L[k]
            w = um[:, k][:, None]
            cov_k = (w * diff).T @ diff / w.sum()
            cov_k += np.eye(p) * 1e-6
            covs.append(cov_k)

        # ===== Passo 3: probabilidades a priori =====
        prior = um.sum(axis=0)
        prior = prior / prior.sum()
        prior = np.clip(prior, 1e-12, None)

        # ===== Passo 4: distâncias Gath-Geva =====
        # D_ik = (2*pi)^(p/2) * sqrt(det(F_k))/P_k
        #        * exp(0.5 * Mahalanobis^2)
        #
        # Calculamos em log para evitar overflow.
        logdist = np.zeros((n, c))
        for k in range(c):
            inv_cov = np.linalg.inv(covs[k])
            sign, logdet_cov = np.linalg.slogdet(covs[k])
            diff = data - L[k]
            mahal = np.sum(diff @ inv_cov * diff, axis=1)

            logdist[:, k] = (
                0.5 * p * np.log(2.0 * np.pi)
                + 0.5 * logdet_cov
                - np.log(prior[k])
                + 0.5 * mahal
            )

        # ===== Passo 5: atualizar pertinências =====
        # U_ik proporcional a D_ik^(-1/(m-1)).
        score = -logdist / (m - 1.0)
        score -= np.max(score, axis=1, keepdims=True)
        weights = np.exp(score)
        U = weights / weights.sum(axis=1, keepdims=True)

        # ===== Critério objetivo =====
        # Exp limitado apenas para estabilidade numérica.
        dist = np.exp(np.clip(logdist, -700, 700))
        J = np.sum((U ** m) * dist)

        # ===== Checar convergência =====
        if np.linalg.norm(U - Ubefore) < tol:
            break

    labels = np.argmax(U, axis=1)

    result = [J, labels, U, count, 0]
    return result
