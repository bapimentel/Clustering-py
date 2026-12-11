"""Registry of every clustering method in the methods/ folder.

All experiment scripts choose a method by name through this module, so every
script accepts exactly the same methods. To add a new method, save its file in
methods/ and add one line to METHODS below; unregistered_modules() lists the
files of methods/ that are not registered yet (it should return an empty list).

A method is run with run_method(name, data, centers, parM), where
    data     array (n_objects, n_variables)
    centers  indices of the objects used as initial prototypes, one per cluster
    parM     fuzzifier m (not used by KMeans, IMFCM_PSO and IMFCM_PSO2)
and always returns the list
    [J, labels, U, n_iterations, elapsed_seconds, ...]
J is the objective function of the final partition, labels the hard partition
and U the membership matrix (n_objects, n_clusters). The IMFCM variants add a
dict of interpretation indices at position 5 (RMFCM / Auto_RMFCM: lambda and the
interpretation indices of RMFCM.interpretation_indices), and IMFCM_PSO / IMFCM_PSO2 add
the value selected by their particle swarm (m and alpha) at position 6.

execute() runs a method from several initializations and keeps the best run;
it is the function used by the experiment scripts.
"""
import importlib
import time
from pathlib import Path

import numpy as np


def _standard(module, *extra_args):
    """Method `module`.`module`(data, centers, parM, *extra_args), imported only when it is used."""
    def run(data, centers, parM):
        method = getattr(importlib.import_module(f'{__package__}.{module}'), module)
        return method(data, centers, parM, *extra_args)
    return run


def _kmeans(data, centers, parM):
    """Hard K-means. parM is not used; U is the 0/1 membership matrix of the partition."""
    from .KMeans import KMeans
    model = KMeans(K=len(centers), nRep=100)  # nRep is the maximum number of iterations
    state = np.random.get_state()  # predict() reseeds NumPy: keep the random stream of the experiment
    try:
        labels, elapsed, J = model.predict(data, 0, centers)
    finally:
        np.random.set_state(state)
    labels = labels.astype(int)
    U = np.eye(len(centers))[labels]
    return [J, labels, U, model.n_iter, elapsed]


def _imfcm_pso(data, centers, parM):
    """IMFCM with the fuzzifier m chosen by particle swarm optimization (parM is not used)."""
    from .IMFCM_PSO import IMFCM_PSO
    return IMFCM_PSO(data, centers)


def _imfcm_pso2(data, centers, parM):
    """IMFCM with m = 2 and the parameter alpha chosen by particle swarm optimization (parM is not used)."""
    from .IMFCM_PSO2 import IMFCM_PSO2
    return IMFCM_PSO2(data, centers)


def _imfcm_gpu(data, centers, parM):
    """GPU version of IMFCM. Needs CuPy and an NVIDIA GPU; the results are copied back to NumPy."""
    try:
        import cupy as cp
    except ImportError as error:
        raise ImportError('IMFCM_g runs on the GPU: it needs CuPy (for example, pip install cupy-cuda12x) '
                          'and an NVIDIA GPU.') from error
    from .IMFCM_g import IMFCM_g
    J, labels, U, count, elapsed, indices = IMFCM_g(data, centers, parM)
    indices = {key: float(value) for key, value in indices.items()}
    return [float(J), cp.asnumpy(labels), cp.asnumpy(U), count, elapsed, indices]


# Method name -> function(data, centers, parM). Each name is also the name of its file in methods/.
METHODS = {
    'KMeans': _kmeans,                         # hard K-means (reference)
    'FCM': _standard('FCM'),                   # fuzzy c-means
    'FCM_D': _standard('FCM_D'),               # adaptive distance per cluster and variable
    'FCM_S': _standard('FCM_S'),               # adaptive distance per variable
    'FCM_WD': _standard('FCM_WD'),             # weighted membership and distance
    'FCM_PFCV': _standard('FCM_PFCV'),         # one adaptive quadratic distance for all clusters
    'FCM_Mahalanobis': _standard('FCM_Mahalanobis'),
    'FCM_CM': _standard('FCM_CM'),             # common Mahalanobis distance
    'FCM_SM': _standard('FCM_SM'),             # standard Mahalanobis distance
    'FCM_MahalanobisFisher': _standard('FCM_MahalanobisFisher'),
    'GK': _standard('GK'),                     # Gustafson-Kessel
    'GG': _standard('GG'),                     # Gath-Geva
    'MFCM': _standard('MFCM'),                 # multivariate fuzzy c-means
    'FCM_MFCM': _standard('FCM_MFCM', 0.5),    # hybrid FCM + MFCM, eta = 0.5
    'IMFCM': _standard('IMFCM'),               # MFCM with variable weights (first version)
    'IMFCM2': _standard('IMFCM2'),
    'IMFCM3': _standard('IMFCM3'),
    'IMFCM4': _standard('IMFCM4'),             # IMFCM2 with the prototype that minimizes J
    'IMFCM_PSO': _imfcm_pso,
    'IMFCM_PSO2': _imfcm_pso2,
    'IMFCM_g': _imfcm_gpu,                     # needs CuPy and an NVIDIA GPU
    'RMFCM': _standard('RMFCM'),               # regularized MFCM, lambda = 1e-3 (common fixed reference)
    'Auto_RMFCM': _standard('Auto_RMFCM'),     # RMFCM with lambda from the marginal dispersions
}

# RMFCM with other fixed values of lambda (sensitivity grid), named RMFCM_<lambda>,
# for example RMFCM_0.0001. RMFCM itself is lambda = 1e-3.
RMFCM_LAMBDAS = [1e-5, 1e-4, 3e-4, 6e-4, 1.5e-3, 2e-3, 3e-3, 1e-2, 0.03, 0.05, 0.1, 0.3]
for _lam in RMFCM_LAMBDAS:
    METHODS[f'RMFCM_{_lam:g}'] = _standard('RMFCM', _lam)

AVAILABLE_METHODS = sorted(METHODS)

# Files of methods/ that are not clustering methods.
_NOT_METHODS = {'__init__', 'registry'}


def run_method(name, data, centers, parM=2.0):
    """Run one clustering method once, from the initial prototypes data[centers]."""
    if name not in METHODS:
        raise ValueError(f'Unknown method {name!r}. Available methods: {", ".join(AVAILABLE_METHODS)}.')
    return METHODS[name](data, centers, parM)


def unregistered_modules():
    """Method files in methods/ that are missing from METHODS (an empty list means all are registered)."""
    files = {path.stem for path in Path(__file__).resolve().parent.glob('*.py')}
    return sorted(files - _NOT_METHODS - set(METHODS))


def execute(nRep, dataset, centersAll, exec_time, method, parM=2):
    """Run `method` nRep times, once per row of centersAll, and keep the run with the lowest J.

    centersAll has one row per run with the indices of the initial prototypes. exec_time is
    not used; it is kept so that existing calls keep working. Returns a dict with
        Jmin       lowest objective function
        bestL      labels of that run
        bestM      membership matrix of that run
        exec_time  elapsed time reported by that run
        indices    interpretation indices (IMFCM variants) or None
        bestPar    fuzzifier of that run (parM, or the m selected by IMFCM_PSO)
        total_time CPU time of the nRep runs (time.process_time)
        lambda     regularization factor of RMFCM / Auto_RMFCM (NaN for the other methods)
        n_iter     iterations of the kept run
    """
    Jmin = np.inf
    best = None
    start = time.process_time()

    for r in range(nRep):
        print(f'Rep: {r+1}/{nRep}')
        centers = list(map(int, centersAll[r,].tolist()))
        resp = run_method(method, dataset, centers, parM)

        if resp[0] < Jmin:  # runs whose J is NaN are never kept
            Jmin = resp[0]
            best = resp

    total_time = time.process_time() - start

    if best is None:
        raise RuntimeError(f'{method}: none of the {nRep} runs returned a finite objective function J.')

    indices = best[5] if len(best) > 5 and isinstance(best[5], dict) else None
    bestPar = best[6] if method == 'IMFCM_PSO' else parM
    lam = indices.get('lambda', np.nan) if indices is not None else np.nan

    return {'Jmin': best[0], 'bestL': best[1], 'bestM': best[2], 'exec_time': best[4],
            'indices': indices, 'bestPar': bestPar, 'total_time': total_time, 'lambda': lam,
            'n_iter': best[3]}
