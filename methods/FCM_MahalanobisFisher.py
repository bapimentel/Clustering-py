# # ============================================================
# # Proposed iterative method: MFCM with Mahalanobis metric + Fisher
# # (previous version, kept for reference; the active version is below)
# # ============================================================

# import numpy as np
# from timeit import default_timer as timer


# # -----------------------------
# # Covariance regularization
# # -----------------------------
# def _regularize_cov(S, lam):
#     p = S.shape[0]
#     return (1 - lam) * S + lam * np.eye(p)


# # -----------------------------
# # Fisher direction
# # -----------------------------
# def _fisher_direction(X, U, C, m=2.0, eps=1e-6):
#     n, p = X.shape
#     c = C.shape[0]
#     Um = U**m
#     w = Um.sum(axis=0)
#     mu = X.mean(axis=0)

#     # Between-cluster scatter
#     Sb = np.zeros((p, p))
#     for i in range(c):
#         d = (C[i] - mu).reshape(-1, 1)
#         Sb += w[i] * (d @ d.T)

#     # Within-cluster scatter
#     Sw = np.zeros((p, p))
#     for i in range(c):
#         Xm = X - C[i]
#         Wi = Um[:, i][:, None]
#         Si = (Xm * Wi).T @ Xm / (Wi.sum() + 1e-12)
#         Sw += Si

#     # Regularization
#     Sw += eps * np.trace(Sw) / (p + 1e-12) * np.eye(p)

#     # Discriminant vector
#     vals, vecs = np.linalg.eig(np.linalg.pinv(Sw) @ Sb)
#     v = vecs[:, np.argmax(vals.real)].real
#     v /= (np.linalg.norm(v) + 1e-12)

#     fisher = (v @ Sb @ v) / (v @ Sw @ v + 1e-12)
#     return v, fisher


# # -----------------------------
# # MFCM with Mahalanobis + initial memberships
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

#         # Mahalanobis distances
#         D = np.empty((n, c))
#         for i in range(c):
#             invSi = np.linalg.inv(covs[i])
#             Xm = X - C[i]
#             D[:, i] = np.sum(Xm @ invSi * Xm, axis=1)

#         D = np.clip(D, 1e-12, None)

#         # Membership update
#         num = D[:, :, None]
#         den = D[:, None, :]
#         U_new = 1.0 / np.sum((num / den) ** (1.0 / (m - 1.0)), axis=2)

#         # Stopping criterion
#         if np.linalg.norm(U_new - U) < tol:
#             U = U_new
#             break

#         U = U_new

#     return U, C, covs


# # -----------------------------
# # Main function (FCM interface)
# # -----------------------------
# def FCM_MahalanobisFisher(data, centers, parM,
#                       lam=0.1, beta=1,
#                       max_outer=20, inner_iters=40,
#                       tol=1e-6, seed=0):
#     start = timer()
#     rng = np.random.default_rng(seed)
#     n, p = data.shape
#     c = len(centers)

#     # Initial U
#     U = rng.dirichlet(np.ones(c), size=n)

#     # Initial Fisher direction
#     v, _ = _fisher_direction(data, U, data[centers, :], m=parM)
#     L_prev = np.inf
#     count = 0

#     for it in range(max_outer):
#         count += 1

#         # MFCM-Mahalanobis step
#         U, C, covs = fcm_mahalanobis_with_init(
#             data, U, m=parM, lam=lam,
#             max_iter=inner_iters, tol=tol
#         )

#         # Fisher direction
#         v, fisher_val = _fisher_direction(data, U, C, m=parM)

#         # Combined criterion
#         J = np.sum(U**parM) - beta * fisher_val

#         # Convergence check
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
# Numerical utilities
# ------------------------------------------------------------
def _as_num_clusters(centers):
    if isinstance(centers, int):
        return centers
    try:
        return len(centers)
    except Exception:
        raise ValueError("centers must be an integer or a list of centroids.")

def _regularize_cov(S, lam=1e-6):
    p = S.shape[0]
    return S + lam * np.trace(S) / (p + 1e-12) * np.eye(p)

def _mahal_distances(X, C, covs):
    n, _ = X.shape
    c = C.shape[0]
    D = np.empty((n, c))
    for i in range(c):
        Xm = X - C[i]
        invSi = np.linalg.inv(covs[i])
        D[:, i] = np.sum(Xm @ invSi * Xm, axis=1)
    return np.clip(D, 1e-12, None)


# ------------------------------------------------------------
# Pairwise Fisher blocks
# ------------------------------------------------------------
def _pair_scatter_mats(X, U, C, i, j, m=2.0, eps=1e-6):
    Um = U ** m
    mu_ij = 0.5 * (C[i] + C[j])
    n_i = Um[:, i].sum()
    n_j = Um[:, j].sum()

    di = (C[i] - mu_ij).reshape(-1, 1)
    dj = (C[j] - mu_ij).reshape(-1, 1)
    Sb = n_i * (di @ di.T) + n_j * (dj @ dj.T)

    Xm_i = X - C[i]
    Xm_j = X - C[j]
    Sw = (Um[:, i][:, None] * Xm_i).T @ Xm_i + (Um[:, j][:, None] * Xm_j).T @ Xm_j
    Sw = _regularize_cov(Sw, eps)
    return Sb, Sw

def _pair_fisher_ratio(X, U, C, i, j, m=2.0, eps=1e-6):
    Sb, Sw = _pair_scatter_mats(X, U, C, i, j, m=m, eps=eps)
    vals, vecs = np.linalg.eig(np.linalg.pinv(Sw) @ Sb)
    v = vecs[:, np.argmax(vals.real)].real
    v /= (np.linalg.norm(v) + 1e-12)
    R = (v @ Sb @ v) / (v @ Sw @ v + 1e-12)
    return v, R


# ------------------------------------------------------------
# Membership update with Fisher weights
# ------------------------------------------------------------
def _update_U_weighted(D, w, m):
    """
    u_ki = [ sum_l ( (d_ki * w_i) / (d_kl * w_l) )^(1/(m-1)) ]^-1
    """
    num = (D * w[None, :])[:, :, None]   # (n, c, 1)
    den = (D * w[None, :])[:, None, :]   # (n, 1, c)
    U = 1.0 / np.sum((num / den) ** (1.0 / (m - 1.0)), axis=2)
    return U


# ------------------------------------------------------------
# Main method (no outer loop)
# ------------------------------------------------------------
def FCM_MahalanobisFisher(data, centers, parM,
                          lam=0.01,
                          max_iter=100,
                          tol=1e-6,
                          verbose=False):
    """
    Simplified version: a single iteration loop.
    Convergence: change in U or change in J below tol.
    """
    start = timer()
    X = np.asarray(data, dtype=float)

    c = _as_num_clusters(centers)

    # Initialization
    #U = rng.dirichlet(np.ones(c), size=X.shape[0])
    U = np.random.dirichlet(np.ones(c), size=X.shape[0])
    J_prev = np.inf
    count = 0

    for it in range(max_iter):
        count += 1

        # Update the centroids
        Um = U ** parM
        C = (Um.T @ X) / (Um.sum(axis=0)[:, None] + 1e-12)

        # Update the covariances
        covs = []
        for i in range(c):
            Xm = X - C[i]
            Si = (Um[:, i][:, None] * Xm).T @ Xm / (Um[:, i].sum() + 1e-12)
            Si = Si + lam * np.trace(np.cov(X.T)) / X.shape[1] * np.eye(X.shape[1])
            covs.append(Si)

        # Mahalanobis distances
        D = _mahal_distances(X, C, covs)

        # Fisher ratios
        R = np.zeros((c, c))
        for i in range(c):
            for j in range(i+1, c):
                _, R_ij = _pair_fisher_ratio(X, U, C, i, j, m=parM)
                R[i, j] = R[j, i] = R_ij

        # Weights w_i
        s = np.zeros(c)
        for i in range(c):
            invs = [1.0 / (R[i, j] + 1e-12) for j in range(c) if j != i and R[i, j] > 0]
            s[i] = np.sum(invs)
        w = s / (np.sum(s) + 1e-12)

        # Update U
        U_new = _update_U_weighted(D, w, parM)

        # Criterion J
        J_total = np.sum((U_new ** parM) * D * w[None, :])

        if verbose:
            print(f"[Iter {it+1:02d}] J={J_total:.6f} dU={np.linalg.norm(U_new - U):.2e}")

        # Stopping criterion
        if np.linalg.norm(U_new - U) < tol or abs(J_prev - J_total) < tol:
            U = U_new
            break

        U, J_prev = U_new, J_total

    labels = np.argmax(U, axis=1)
    elapsed = timer() - start
    return [float(J_total), labels.tolist(), U, int(count), float(elapsed)]
