"""Mathematical core of the controlled synthetic study of RMFCM / Auto-RMFCM.

Everything here reuses methods/RMFCM.py and methods/Auto_RMFCM.py; nothing in the
model is changed. The functions add what the study needs to *observe* the method:

    calibrate(X, m)          Auto-RMFCM rule of the manuscript, with the eligible set
                             J+ = {j : MAD_j > 0}, H, lambda and an explicit status.
    reduced_costs(D, m, lam) A_ik, B_ik, S_ik of the reduced formulation (manuscript
                             notation: A = (sum_j d^-q)^(-1/q), B = sum_j d, S = A + lam B).
    run_rmfcm(X, centers, m, lam)
                             the same alternating loop as methods.RMFCM.RMFCM (same update
                             functions, same stopping rule, same order), returning also
                             the final tensor U, the native prototypes V and the split
                             J = J_local + lam * J_global. tests/ checks that J, labels and
                             Z are identical to methods.RMFCM.RMFCM.

Notation of the code of methods/RMFCM.py: there S_ik = sum_j d^-q and A_ik = sum_j d
(the manuscript's B). Here the manuscript names are used.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from methods import RMFCM as _R  # noqa: E402
from methods.Auto_RMFCM import auto_lambda as _repo_auto_lambda  # noqa: E402

TOL_REL = 1e-6        # manuscript: |J_t - J_{t-1}| <= 1e-6 max(1e-12, |J_{t-1}|)
MAX_UPDATES = 300     # manuscript: at most 300 updates


# ---------------------------------------------------------------------------
# Auto-RMFCM calibration (Section 3.3 of the study prompt / eq. auto-lambda)
# ---------------------------------------------------------------------------
def drop_constant(X):
    """Remove constant columns (the only columns removed before defining p).
    Returns (X_eff, kept_index). Raises if every column is constant."""
    X = np.asarray(X, dtype=float)
    keep = np.flatnonzero(np.ptp(X, axis=0) > 0.0)
    if keep.size == 0:
        raise ValueError("degenerate dataset: every column is constant")
    return X[:, keep], keep


def calibrate(X, m):
    """Auto-RMFCM rule on the representation actually given to the algorithm.

    sigma_j: population standard deviation (ddof=0); MAD_j: raw median absolute
    deviation (no normal-consistency factor). J+ = {j: MAD_j > 0}; r_j = sigma_j MAD_j;
    H = min_{J+} r / max_{J+} r; lambda = H p^-m. Empty J+ (non-constant columns, all
    MAD = 0): lambda = 0 by convention and H undefined (NaN, status 'empty_Jplus').
    X must already be free of constant columns (see drop_constant)."""
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    sigma = X.std(axis=0)
    mad = np.median(np.abs(X - np.median(X, axis=0)), axis=0)
    elig = np.flatnonzero(mad > 0.0)
    r = sigma * mad
    out = {"p": p, "sigma": sigma, "mad": mad, "r": r, "Jplus": elig, "nJplus": int(elig.size)}
    if elig.size == 0:
        out.update(H=np.nan, lam=0.0, beta=0.0, status="empty_Jplus", rmin=np.nan, rmax=np.nan,
                   argmin=-1, argmax=-1)
    else:
        rr = r[elig]
        H = float(rr.min() / rr.max())
        out.update(H=H, lam=H * p ** (-m), beta=H, status="ok", rmin=float(rr.min()), rmax=float(rr.max()),
                   argmin=int(elig[np.argmin(rr)]), argmax=int(elig[np.argmax(rr)]))
    # The repository function must give the same value (it ignores constant columns in
    # the extremes but counts them in p, which is why constants are removed first).
    repo = _repo_auto_lambda(X, m)
    if not np.isclose(repo, out["lam"], rtol=1e-12, atol=0.0):
        raise AssertionError(f"calibration mismatch: repo {repo} vs study {out['lam']}")
    return out


def auxiliary_criterion(lam, rmin, rmax, p, m):
    """C(lambda) = lambda^-1/2 [rmin p^-m + lambda rmax] (auxiliary criterion of the manuscript)."""
    lam = np.asarray(lam, dtype=float)
    return lam ** -0.5 * (rmin * p ** (-m) + lam * rmax)


# ---------------------------------------------------------------------------
# Reduced costs and the alternating optimization
# ---------------------------------------------------------------------------
def distances(X, V):
    """d_ijk as the repository tensor, shape (p, n, c)."""
    return _R.update_distances(np.asarray(X, dtype=float), np.asarray(V, dtype=float))


def reduced_costs(D, m, lam):
    """A_ik, B_ik, S_ik (n, c) from D (p, n, c). A_ik = 0 when some d_ijk = 0 (manuscript rule)."""
    D = np.asarray(D, dtype=float)
    q = 1.0 / (m - 1.0)
    B = D.sum(axis=0)
    zero = (D <= 0.0).any(axis=0)
    with np.errstate(divide="ignore"):
        invsum = np.where(D > 0.0, D, np.inf) ** (-q)
    s = invsum.sum(axis=0)
    with np.errstate(divide="ignore"):
        A = np.where(zero, 0.0, s ** (-1.0 / q))
    return A, B, A + lam * B


def objective_parts(U, Z, D, m):
    """J_local = sum u^m d ; J_global = sum delta^m sum_j d (tensor orientation p x n x c)."""
    Jl = float(np.sum(U ** m * D))
    Jg = float(np.sum((Z ** m) * D.sum(axis=0)))
    return Jl, Jg


def run_rmfcm(X, centers, m, lam, tol=TOL_REL, max_updates=MAX_UPDATES, trace=False):
    """Same loop as methods.RMFCM.RMFCM (initial U and J, then V -> D -> U -> J until
    the relative change rule or max_updates). Returns a dict with J, labels, Z, U, V
    (native prototypes of the last update), n_iter, J_local, J_global and, if trace,
    the per-iteration (J_local, J_global)."""
    X = np.asarray(X, dtype=float)
    V = _R.initialize_prototypes(X, centers)
    D = _R.update_distances(X, V)
    U, Z = _R.update_membership(D, m, lam)
    Wt = _R._weights(U, Z, m, lam)
    J = float(np.vdot(Wt, D))
    tr = [objective_parts(U, Z, D, m)] if trace else None
    count = 0
    while count < max_updates:
        count += 1
        V = _R._prototypes_from_weights(X, Wt, V)
        D = _R.update_distances(X, V)
        U, Z = _R.update_membership(D, m, lam)
        Wt = _R._weights(U, Z, m, lam)
        Jb, J = J, float(np.vdot(Wt, D))
        if trace:
            tr.append(objective_parts(U, Z, D, m))
        if abs(J - Jb) <= tol * max(1e-12, abs(Jb)):
            break
    Jl, Jg = objective_parts(U, Z, D, m)
    return {"J": J, "labels": _R.get_partition(Z), "Z": Z, "U": U, "V": V, "D": D, "n_iter": count,
            "J_local": Jl, "J_global": Jg, "converged": count < max_updates, "trace": tr}


def share_of_regularization(D, m, lam, Jl, Jg):
    """gamma_J = lam J_global / (J_local + lam J_global) and summaries of
    G_ik = p^m A/B and gamma_ik = lam B / (A + lam B) at the final prototypes.
    Undefined entries (B = 0, or A = 0 with lam = 0) are counted, not imputed."""
    p = D.shape[0]
    A, B, S = reduced_costs(D, m, lam)
    pos = B > 0
    G = np.full(B.shape, np.nan)
    G[pos] = p ** m * A[pos] / B[pos]
    gam = np.full(B.shape, np.nan)
    ok = S > 0
    gam[ok] = lam * B[ok] / S[ok]
    den = Jl + lam * Jg
    gJ = lam * Jg / den if den > 0 else np.nan
    return {"gamma_J": gJ, "G": G, "gamma": gam, "n_undef_G": int((~pos).sum()), "n_undef_gamma": int((~ok).sum())}
