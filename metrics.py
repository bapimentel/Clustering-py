"""Evaluation metrics used by the experiments.

FR_Index            fuzzy Rand index between a membership matrix and the reference classes
calculate_accuracy  ARI, NMI, Silhouette, Davies-Bouldin and FR of one clustering result
"""
import numpy as np
from sklearn.metrics import davies_bouldin_score, normalized_mutual_info_score, silhouette_score
from sklearn.metrics.cluster import adjusted_rand_score

_TOL = 1e-9  # rows whose squared norm exceeds 1 by more than this get the exact pair correction


def FR_Index(U, ref):
    """Fuzzy Rand index (FR) between the membership matrix U and the reference classes ref.

    For a pair of objects (a, b), E_ab = 1 - ||u_a - u_b||^2 / k measures how much the
    partition puts them together; the reference gives E_ab = 1 when both objects are in the
    same class and 1 - 2/k when they are not. FR = 1 - mean over all pairs |E_ab(U) - E_ab(ref)|.

    U    array (n_objects, k); its transpose (k, n_objects) is also accepted
    ref  n_objects reference labels with exactly k distinct values (any values, e.g. [1, 3])

    Cost: the pairs are never listed. Writing d = ||u_a - u_b||^2, a pair contributes d / k
    when both objects are in the same class and |2 - d| / k otherwise. Whenever d <= 2,
    |2 - d| = 2 - d, and the sums of d over all pairs and over the pairs of each class follow
    from sum_{a<b} ||u_a - u_b||^2 = n * sum_a ||u_a - mean(u)||^2, in O(n k).
    For non-negative memberships d <= ||u_a||^2 + ||u_b||^2, so d <= 2 is guaranteed when every
    row has squared norm at most 1 (rows summing to 1, crisp rows, ...). Rows above that bound
    only get an exact correction over the pairs they belong to. Matrices with negative entries
    use a blocked pairwise sum that never stores the n x n matrix.
    """
    U = np.asarray(U, dtype=float)
    ref = np.asarray(ref).reshape(-1)

    if U.ndim != 2:
        raise ValueError(f'U must be a two-dimensional matrix, got shape={U.shape}.')

    # U must have one row per object and one column per cluster.
    if U.shape[0] != ref.size:
        if U.shape[1] == ref.size:
            U = U.T
        else:
            raise ValueError('The shape of U does not match the number of labels: '
                             f'U.shape={U.shape}, len(ref)={ref.size}.')

    # Labels such as [1, 3] become [0, 1].
    classes, ref_encoded = np.unique(ref, return_inverse=True)

    nClass = U.shape[1]

    if len(classes) != nClass:
        raise ValueError(
            'The number of reference classes differs from the number of clusters of U: '
            f'reference classes={len(classes)}, fuzzy clusters={nClass}, labels={classes.tolist()}.'
        )

    nObj = U.shape[0]
    nPairs = nObj * (nObj - 1) / 2.0
    if nPairs == 0:
        raise ValueError('FR needs at least two objects.')

    if np.all(U >= -1e-12):
        sum_d_all = nObj * np.sum((U - U.mean(axis=0)) ** 2)
        sum_d_same = 0.0
        pairs_same = 0.0
        for k in range(nClass):
            Uk = U[ref_encoded == k]
            nk = Uk.shape[0]
            if nk > 1:
                sum_d_same += nk * np.sum((Uk - Uk.mean(axis=0)) ** 2)
            pairs_same += nk * (nk - 1) / 2.0
        pairs_different = nPairs - pairs_same
        total = (2.0 * pairs_different + 2.0 * sum_d_same - sum_d_all) / nClass

        # Pairs of different classes with d > 2 contribute d - 2 instead of 2 - d.
        sq_norms = np.einsum('ij,ij->i', U, U)
        risky = np.flatnonzero(sq_norms > 1.0 + _TOL)
        if risky.size:
            total += 2.0 * _excess_over_two(U, ref_encoded, sq_norms, risky) / nClass
    else:
        total = _pairwise_sum(U, ref_encoded, nClass)

    fr = 1.0 - total / nPairs
    return fr


def _block_rows(nObj):
    """Rows per block so that each (block x nObj) temporary array stays around 4 million values."""
    return max(1, min(1024, 4_000_000 // max(nObj, 1)))


def _excess_over_two(U, labels, sq_norms, rows):
    """Sum of max(d - 2, 0) over the pairs of different classes that contain an object of `rows`.

    d = ||u_a - u_b||^2. A pair whose two objects are both in `rows` is counted once.
    """
    nObj = U.shape[0]
    in_rows = np.zeros(nObj, dtype=bool)
    in_rows[rows] = True
    index = np.arange(nObj)
    excess = 0.0
    step = _block_rows(nObj)
    for start in range(0, rows.size, step):
        a = rows[start:start + step]
        d = sq_norms[a, None] + sq_norms[None, :] - 2.0 * (U[a] @ U.T)
        counted = (labels[a, None] != labels[None, :]) & (~in_rows[None, :] | (index[None, :] > a[:, None]))
        excess += np.maximum(d - 2.0, 0.0)[counted].sum()
    return excess


def _pairwise_sum(U, labels, nClass):
    """Sum over the pairs a < b of |E_ab(U) - E_ab(ref)|, in row blocks (general case)."""
    nObj = U.shape[0]
    sq_norms = np.einsum('ij,ij->i', U, U)
    total = 0.0
    step = _block_rows(nObj)
    for a in range(0, nObj, step):
        b = min(nObj, a + step)
        dist_u = sq_norms[a:b, None] + sq_norms[None, :] - 2.0 * (U[a:b] @ U.T)
        dist_ref = 2.0 * (labels[a:b, None] != labels[None, :])
        diff = np.abs(dist_u - dist_ref) / nClass
        upper = np.arange(nObj)[None, :] > np.arange(a, b)[:, None]
        total += diff[upper].sum()
    return total


def calculate_accuracy(L, ref, U, dataset):
    """Scores of one clustering result, as the list [ARI, NMI, Silhouette, Davies-Bouldin, FR].

    L        hard labels found by the method
    ref      reference classes
    U        membership matrix (n_objects, n_clusters)
    dataset  the data that was clustered (for Silhouette and Davies-Bouldin)

    ARI and NMI are always defined, even when the method finds a single cluster, so they are
    never discarded. Silhouette and Davies-Bouldin are NaN when the partition has fewer than two
    clusters (or one cluster per object), and FR is NaN when it cannot be computed (for
    instance, when U has a different number of clusters than ref has classes).
    """
    ari = adjusted_rand_score(L, ref)
    nmi = normalized_mutual_info_score(ref, L, average_method='arithmetic')

    n_labels = len(np.unique(L))
    valid_internal = 2 <= n_labels < len(dataset)

    if valid_internal:
        try:
            silhouette = silhouette_score(dataset, L)
        except (ValueError, FloatingPointError):
            silhouette = np.nan

        try:
            db = davies_bouldin_score(dataset, L)
            if not np.isfinite(db):
                db = np.nan
        except (ValueError, FloatingPointError, ZeroDivisionError):
            db = np.nan
    else:
        silhouette = np.nan
        db = np.nan

    try:
        fr = FR_Index(U, ref)
        if not np.isfinite(fr):
            fr = np.nan
    except (ValueError, IndexError, FloatingPointError, ZeroDivisionError):
        fr = np.nan

    return [ari, nmi, silhouette, db, fr]
