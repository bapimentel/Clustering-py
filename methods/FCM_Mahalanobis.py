# Fuzzy C-means algorithm based on standard mahalanobis distances
# https://www.researchgate.net/profile/Hsiang-Chuan-Liu-2/publication/228407460_Fuzzy_C-means_algorithm_based_on_standard_mahalanobis_distances/links/564efdd908aefe619b112497/Fuzzy-C-means-algorithm-based-on-standard-mahalanobis-distances.pdf

import numpy as np

def FCM_Mahalanobis(data, centers, parM=2, max_iter=100, tol=1e-5):
    """
    FCM-M: Fuzzy C-Means with an adaptive Mahalanobis distance per cluster.
    Inputs:
        data    : ndarray (n_samples, n_features)
        centers : number of clusters (c) or list of indices (one per cluster)
        parM    : fuzzifier m
    Output:
        result = [J, L, Ubefore, count, 0]
    """
    #np.random.seed(seed)
    n, p = data.shape
    if isinstance(centers, int):
        c = centers
    else:
        c = len(centers)   # centers given as a list of indices
    m = parM

    # Initial membership matrix
    U = np.random.dirichlet(np.ones(c), size=n)

    for count in range(1, max_iter + 1):
        Ubefore = U.copy()

        # ===== Step 1: prototypes =====
        um = U ** m
        denom = um.sum(axis=0)[:, None]  # sum per cluster
        L = (um.T @ data) / denom        # centroids (c, p)

        # ===== Step 2: covariances =====
        covs = []
        for k in range(c):
            diff = data - L[k]
            w = um[:, k][:, None]
            cov_k = (w * diff).T @ diff / w.sum()
            cov_k += np.eye(p) * 1e-6  # regularization
            covs.append(cov_k)

        # ===== Step 3: FCM-M distances =====
        dist = np.zeros((n, c))
        for k in range(c):
            inv_cov = np.linalg.inv(covs[k])
            diff = data - L[k]
            _, logdet_cov = np.linalg.slogdet(covs[k])
            dist[:, k] = np.sum(diff @ inv_cov * diff, axis=1) + logdet_cov

        dist = np.clip(dist, 1e-12, None)

        # ===== Step 4: update the memberships =====
        tmp = (dist[:, :, None] / dist[:, None, :]) ** (1.0 / (m - 1.0))
        U = 1.0 / tmp.sum(axis=2)

        # ===== Objective function =====
        J = np.sum((U ** m) * dist)

        # ===== Convergence check =====
        if np.linalg.norm(U - Ubefore) < tol:
            break

    labels = np.argmax(U, axis=1)

    result = [J, labels, U, count, 0]
    return result