# Partitional fuzzy clustering methods based on adaptive quadratic distances
# https://www.sciencedirect.com/science/article/abs/pii/S0165011406002557

import numpy as np


def FCM_PFCV(data, centers, parM, max_iter=100, tol=1e-6):
    """
    FCM-PFCV.

    Parameters
    ----------
    data : ndarray, shape (n_samples, n_features)
        Data matrix.
    centers : sequence of int
        Indices of observations used as initial prototypes.
        The number of indices defines the number of clusters.
    parM : float
        Fuzzifier m, with m > 1.
    max_iter : int, optional
        Maximum number of iterations.
    tol : float, optional
        Convergence tolerance for the objective function.

    Returns
    -------
    result : list
        [J, L, U, count, 0], following the same interface used by GK.py.
    """
    data = np.asarray(data, dtype=np.float64)

    if data.ndim != 2:
        raise ValueError("data must be a 2-D array.")
    if parM <= 1.0:
        raise ValueError("parM must be greater than 1.")

    n, p = data.shape
    c = len(centers)

    if c < 1:
        raise ValueError("centers must contain at least one prototype index.")

    # Use the supplied prototype indices to build a valid initial fuzzy
    # partition. From this point onward, the iteration follows the order
    # described in the paper: prototypes -> pooled metric -> memberships.
    P0 = data[centers, :].copy()
    D0 = update_distances_quadratic(data, P0, np.eye(p))
    U = update_membership(D0, parM)

    J = np.inf
    count = 0

    while count < max_iter:
        count += 1

        # Representation step - Stage 1, Eq. (3)
        P = update_prototypes(data, U, parM)

        # Representation step - Stage 2, Eq. (7):
        # M = det(Q)^(1/p) Q^(-1),
        # Q = sum_i sum_k u_ki^m (x_k-g_i)(x_k-g_i)^T
        M = update_matrix_covariance(data, P, U, parM)

        # Adaptive quadratic distances, Eq. (6)
        D = update_distances_quadratic(data, P, M)

        # Allocation step, Eq. (8)
        U_new = update_membership(D, parM)

        # Objective function J2, Eq. (5)
        J_new = update_criterion(U_new, D, parM)

        converged = abs(J_new - J) < tol

        # Store the most recently computed partition/objective before
        # checking the stopping condition.
        U = U_new
        J = J_new

        if converged:
            break

    L = np.argmax(U, axis=1)
    return [J, L, U, count, 0]


# ============================
# Funcoes auxiliares otimizadas
# ============================

def initialize_membership(nObj, nProt):
    # Kept for interface/style compatibility with GK.py.
    U = np.random.rand(nObj, nProt)
    U /= U.sum(axis=1, keepdims=True)
    return U


def update_prototypes(data, U, m):
    um = U ** m
    denominator = um.sum(axis=0)[:, None]
    denominator = np.maximum(denominator, 1e-15)
    return (um.T @ data) / denominator


def update_matrix_covariance(data, P, U, m, epsilon=1e-8):
    """
    Computes the single adaptive matrix M shared by all clusters.

    Paper Eq. (7):
        Q = sum_i C_i
        C_i = sum_k u_ki^m (x_k-g_i)(x_k-g_i)^T
        M = det(Q)^(1/p) Q^(-1)

    A small diagonal regularization and pseudo-inverse are used, in the
    same numerical-stability spirit as the current GK.py implementation.
    """
    _, nVar = data.shape
    nProt = P.shape[0]
    um = U ** m

    Q = np.zeros((nVar, nVar), dtype=np.float64)

    for k in range(nProt):
        dif = data - P[k]
        Q += (um[:, k][:, None] * dif).T @ dif

    # Numerical stabilization
    Q = (Q + Q.T) / 2.0
    Q = Q + epsilon * np.eye(nVar)

    sign, logdet = np.linalg.slogdet(Q)

    # With the regularization above Q should be positive definite.
    # This fallback protects against numerical pathologies.
    if sign <= 0 or not np.isfinite(logdet):
        eigvals, eigvecs = np.linalg.eigh(Q)
        eigvals = np.maximum(eigvals, epsilon)
        Q = eigvecs @ np.diag(eigvals) @ eigvecs.T
        Q = (Q + Q.T) / 2.0
        sign, logdet = np.linalg.slogdet(Q)

    det_root = np.exp(logdet / nVar)
    M = det_root * np.linalg.pinv(Q)

    # Keep the metric symmetric up to numerical precision.
    M = (M + M.T) / 2.0

    return M


def update_distances_quadratic(data, P, M):
    nObj = data.shape[0]
    nProt = P.shape[0]
    D = np.zeros((nObj, nProt), dtype=np.float64)

    for k in range(nProt):
        dif = data - P[k]
        D[:, k] = np.einsum('ij,jk,ik->i', dif, M, dif)

    # Avoid negative values caused only by floating-point roundoff.
    D = np.maximum(D, 0.0)
    return D


def update_membership(D, m):
    # Same vectorized form used in GK.py.
    D = np.maximum(D, 1e-10)
    expo = 1.0 / (m - 1.0)
    invD = (1.0 / D) ** expo
    U = invD / invD.sum(axis=1, keepdims=True)
    return U


def update_criterion(U, D, m):
    return np.sum((U ** m) * D)
