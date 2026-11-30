# Gath-Geva (GG) fuzzy clustering (fuzzy maximum likelihood estimation)
# Gath, I., & Geva, A. B. (1989). Unsupervised optimal fuzzy clustering.
# IEEE Transactions on Pattern Analysis and Machine Intelligence, 11(7), 773-781.
# https://doi.org/10.1109/34.192473


import numpy as np

def GG(data, centers, parM=2, max_iter=100, tol=1e-5):
    """
    Gath-Geva (GG) fuzzy clustering.
    Inputs:
        data    : ndarray (n_samples, n_features)
        centers : number of clusters (c) or list of indices (one per cluster)
        parM    : fuzzifier m
    Output:
        result = [J, labels, U, count, 0]
    """
    data = np.asarray(data, dtype=float)
    n, p = data.shape

    if isinstance(centers, int):
        c = centers
    else:
        c = len(centers)

    m = parM

    # Initial membership matrix
    U = np.random.dirichlet(np.ones(c), size=n)

    for count in range(1, max_iter + 1):
        Ubefore = U.copy()

        # ===== Step 1: prototypes =====
        um = U ** m
        denom = um.sum(axis=0)[:, None]
        L = (um.T @ data) / denom

        # ===== Step 2: fuzzy covariance of each cluster =====
        covs = []
        for k in range(c):
            diff = data - L[k]
            w = um[:, k][:, None]
            cov_k = (w * diff).T @ diff / w.sum()
            cov_k += np.eye(p) * 1e-6
            covs.append(cov_k)

        # ===== Step 3: prior probabilities =====
        prior = um.sum(axis=0)
        prior = prior / prior.sum()
        prior = np.clip(prior, 1e-12, None)

        # ===== Step 4: Gath-Geva distances =====
        # D_ik = (2*pi)^(p/2) * sqrt(det(F_k))/P_k
        #        * exp(0.5 * Mahalanobis^2)
        #
        # Computed in log scale to avoid overflow.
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

        # ===== Step 5: update the memberships =====
        # U_ik is proportional to D_ik^(-1/(m-1)).
        score = -logdist / (m - 1.0)
        score -= np.max(score, axis=1, keepdims=True)
        weights = np.exp(score)
        U = weights / weights.sum(axis=1, keepdims=True)

        # ===== Objective function =====
        # The exponent is clipped only for numerical stability.
        dist = np.exp(np.clip(logdist, -700, 700))
        J = np.sum((U ** m) * dist)

        # ===== Convergence check =====
        if np.linalg.norm(U - Ubefore) < tol:
            break

    labels = np.argmax(U, axis=1)

    result = [J, labels, U, count, 0]
    return result
