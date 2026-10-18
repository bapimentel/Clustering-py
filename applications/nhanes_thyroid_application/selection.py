"""Regra da 3ª derivada e critério de admissibilidade, em paralelo (mesma lógica de thyroid_application)."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

import core as C  # noqa: E402

T = C.T
N_JOBS = 14
N_BOOT, N_REP_BOOT, N_REP_FULL = 20, 5, 20


def _J(X, idx, m, k, seed):
    return T.fit_imfcm(X[idx], m, k, N_REP_BOOT, seed)["J"]


def _adm_row(X, m, k, seed):
    r = T.fit_imfcm(X, m, k, N_REP_FULL, seed)
    sizes = np.bincount(r["labels"], minlength=k)
    med = float(np.median(r["memb"].max(axis=1)))
    nd, amax = T.distinct_prototypes(r["P"]), float(r["A"].max())
    return {"k": k, "m": m, "Distinct prototypes": nd, "Empty clusters": int((sizes == 0).sum()),
            "Median largest membership": med, "Max a_ij": amax,
            "Admissible": bool(nd == k and (sizes > 0).all() and 1.5 / k < med < 0.9 and amax < 0.5)}


def select_m(X, k, seed=T.SEED, grid=T.M_GRID):
    rng = np.random.default_rng(seed)
    boots = [rng.choice(len(X), size=len(X), replace=True) for _ in range(N_BOOT)]
    vals = Parallel(n_jobs=N_JOBS)(delayed(_J)(X, i, m, k, seed + b) for m in grid for b, i in enumerate(boots))
    J = np.array(vals).reshape(len(grid), N_BOOT)
    g = np.asarray(grid, float)
    Jbar = J.mean(axis=1)
    d1 = np.gradient(Jbar, g)
    d2 = np.gradient(d1, g)
    d3 = np.gradient(d2, g)
    return dict(k=k, grid=g, J=J, Jbar=Jbar, d1=d1, d2=d2, d3=d3,
                m1=T.first_peak(d1, g), m2=T.first_peak(d2, g), m3=T.first_peak(d3, g))


def admissibility(X, k, seed=T.SEED, grid=T.M_GRID):
    return pd.DataFrame(Parallel(n_jobs=N_JOBS)(delayed(_adm_row)(X, m, k, seed) for m in grid))
