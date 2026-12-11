# Automatic Regularized Multivariate Fuzzy C-Means (Auto-RMFCM)
#
# RMFCM (methods/RMFCM.py) with the regularization factor computed once from the
# marginal dispersions of the data, without labels:
#     lam = min_j(sigma_j * MAD_j) / (p^m * max_j(sigma_j * MAD_j))
# sigma_j is the population standard deviation and MAD_j the median absolute
# deviation (not rescaled). min and max run only over the variables with MAD_j > 0:
# binary or very discrete variables have MAD_j = 0, and letting them in would give
# lam = 0 (plain MFCM) for the whole dataset. If no variable has MAD_j > 0, lam = 0.
# Constant variables must be removed before (datasets_real already does it).
#
# auto_lambda() is cached per data matrix, so the experiment scripts, which call the
# method once per initialization, compute lam only once per dataset and condition;
# the reported time of the first run includes the calibration.

import time

import numpy as np

from .RMFCM import RMFCM

_CACHE = {'key': None, 'lam': None}


def auto_lambda(data, parM):
    data = np.asarray(data, dtype=float)
    p = data.shape[1]
    sigma = data.std(axis=0)
    mad = np.median(np.abs(data - np.median(data, axis=0)), axis=0)
    prod = (sigma * mad)[mad > 0.0]
    if prod.size == 0 or prod.min() <= 0.0:
        return 0.0
    return float(prod.min() / (p ** parM * prod.max()))


def Auto_RMFCM(data, centers, parM, tol=1e-6, max_iteration=300, interpretation=True):
    start = time.process_time()
    data = np.asarray(data, dtype=float)
    key = (id(data), data.shape, float(parM), float(data.sum()))
    if _CACHE['key'] != key:
        _CACHE['key'] = key
        _CACHE['lam'] = auto_lambda(data, parM)
    lam = _CACHE['lam']
    calib = time.process_time() - start

    # The interpretation indices (RMFCM.interpretation_indices) use lam = lambda_A.
    result = RMFCM(data, centers, parM, lam, tol, max_iteration, interpretation)
    result[4] += calib
    return result
