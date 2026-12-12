"""Parameterized Gaussian-mixture generator with paired latent noise.

A condition is a dict (see design.py). For replica r of seed block b, each group i has
its own reservoir of standard normal vectors z ~ N(0, I) drawn from the seed
(b, r, i, latent_tag). Group sizes are fixed (largest-remainder rounding that preserves
n), and group i uses the first n_i vectors of its reservoir (prefixes), so conditions
that differ only in proportions, means or covariances share the same latent noise and
are paired. X_i = mu_i + z L_i^T with L_i L_i^T = Sigma_i.

Labels and population parameters are returned for evaluation only.
"""
from __future__ import annotations

import hashlib

import numpy as np
from scipy.special import logsumexp


# ---------------------------------------------------------------------------
# seeds
# ---------------------------------------------------------------------------
def seed_of(*parts) -> int:
    """Deterministic 63-bit seed from any tuple of str/int parts (md5, not Python hash)."""
    h = hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:15], 16)


def rng_of(*parts):
    return np.random.default_rng(seed_of(*parts))


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------
def C(a):
    """C(a) = diag(sqrt a, 1/sqrt a): det 1, eigenvalue ratio a."""
    return np.diag([np.sqrt(a), 1.0 / np.sqrt(a)])


def Cswap(a):
    return np.diag([1.0 / np.sqrt(a), np.sqrt(a)])


def trace_normalized(S):
    """2 S / tr(S) (trace-preserving sensitivity protocol, p = 2)."""
    S = np.asarray(S, dtype=float)
    return S.shape[0] * S / np.trace(S)


def corr_cov(sd, rho):
    """Sigma = D R(rho) D for p = 2 with marginal standard deviations sd."""
    Dm = np.diag(sd)
    R = np.array([[1.0, rho], [rho, 1.0]])
    return Dm @ R @ Dm


def rotation(theta_deg):
    t = np.deg2rad(theta_deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


DIRECTIONS = {"X": np.array([1.0, 0.0]), "Y": np.array([0.0, 1.0]), "D": np.array([1.0, 1.0]) / np.sqrt(2.0)}


def mean_for_separation(D, e, S1, S2):
    """mu_2 = D e / sqrt(e^T Sbar^-1 e), mu_1 = 0: Mahalanobis distance D in the
    unweighted average metric Sbar = (S1 + S2)/2."""
    e = np.asarray(e, dtype=float)
    e = e / np.linalg.norm(e)
    Sbar = 0.5 * (np.asarray(S1, float) + np.asarray(S2, float))
    return D * e / np.sqrt(e @ np.linalg.solve(Sbar, e))


def mahalanobis_sep(mu1, mu2, S1, S2):
    d = np.asarray(mu2, float) - np.asarray(mu1, float)
    Sbar = 0.5 * (np.asarray(S1, float) + np.asarray(S2, float))
    return float(np.sqrt(d @ np.linalg.solve(Sbar, d)))


def group_sizes(n, props):
    """Fixed sizes by largest remainder (deterministic, preserves n; ties -> lower index)."""
    props = np.asarray(props, dtype=float)
    props = props / props.sum()
    raw = n * props
    base = np.floor(raw).astype(int)
    rem = n - base.sum()
    order = np.argsort(-(raw - base), kind="stable")
    base[order[:rem]] += 1
    return base


def factor(S):
    """L with L L^T = S (Cholesky; exact for diagonal matrices)."""
    return np.linalg.cholesky(np.asarray(S, dtype=float))


# ---------------------------------------------------------------------------
# population quantities
# ---------------------------------------------------------------------------
def log_gauss(X, mu, S):
    X = np.atleast_2d(X)
    L = factor(S)
    z = np.linalg.solve(L, (X - mu).T)
    p = X.shape[1]
    return -0.5 * np.sum(z * z, axis=0) - np.log(np.diag(L)).sum() - 0.5 * p * np.log(2 * np.pi)


def posterior(X, mus, Sigmas, props):
    """True posterior q_ik = P(Z = i | x_k) of one observation in the mixture with the
    predefined proportions (log-space). Shape (n, c)."""
    props = np.asarray(props, float) / np.sum(props)
    L = np.column_stack([np.log(props[i]) + log_gauss(X, mus[i], Sigmas[i]) for i in range(len(mus))])
    return np.exp(L - logsumexp(L, axis=1, keepdims=True))


def bayes_error(mus, Sigmas, props, n_mc=400_000, seed=0):
    """Monte Carlo Bayes error (0-1 loss) of the population, with its MC standard error,
    plus the MAP assignments' ARI on that independent sample (diagnostic reference)."""
    from sklearn.metrics import adjusted_rand_score
    rng = np.random.default_rng(seed)
    props = np.asarray(props, float) / np.sum(props)
    sizes = rng.multinomial(n_mc, props)
    Xs, ys = [], []
    for i, ni in enumerate(sizes):
        Xs.append(rng.standard_normal((ni, len(mus[i]))) @ factor(Sigmas[i]).T + mus[i])
        ys.append(np.full(ni, i))
    X, y = np.vstack(Xs), np.concatenate(ys)
    q = posterior(X, mus, Sigmas, props)
    pred = q.argmax(axis=1)
    err = 1.0 - q.max(axis=1)  # expected 0-1 loss of the MAP rule at each point
    return {"bayes_error": float(err.mean()), "bayes_error_se": float(err.std(ddof=1) / np.sqrt(n_mc)),
            "map_misclass": float(np.mean(pred != y)), "map_ari": float(adjusted_rand_score(y, pred))}


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------
def sample(cond, block, rep):
    """Draw replica `rep` of seed block `block` for condition `cond`.

    Returns dict(X, y, mus, Sigmas, props, sizes, clean_mask, info). Extra columns,
    contamination and transformations declared in the condition are applied here, in
    this order: mixture -> distribution shape -> extra columns -> contamination ->
    dependence permutation -> transformation (rotation / scaling / preprocessing)."""
    mus = [np.asarray(v, float) for v in cond["mus"]]
    Sig = [np.asarray(S, float) for S in cond["Sigmas"]]
    props = np.asarray(cond["props"], float)
    n = int(cond["n"])
    sizes = group_sizes(n, props)
    tag = cond.get("latent_tag", "base")
    p0 = len(mus[0])
    res_len = int(cond.get("reservoir", max(n, 500)))
    Xs, ys = [], []
    for i, ni in enumerate(sizes):
        rng = rng_of("latent", block, rep, i, tag, p0, res_len)
        z = latent_draw(rng, res_len, p0, cond.get("shape", "normal"), cond.get("shape_par"))[:ni]
        Xs.append(mus[i] + z @ factor(Sig[i]).T)
        ys.append(np.full(ni, i))
    X, y = np.vstack(Xs), np.concatenate(ys)
    clean = np.ones(len(y), dtype=bool)
    info = {}
    for ex in cond.get("extras", []):
        X, info_ex = add_extra(X, y, ex, block, rep)
        info.update(info_ex)
    if cond.get("contamination"):
        X, y, clean = contaminate(X, y, cond, block, rep)
    if cond.get("dependence"):
        X = permute_dependence(X, y, cond["dependence"], block, rep)
    for tr in cond.get("transforms", []):
        X = transform(X, tr)
    return {"X": X, "y": y, "mus": mus, "Sigmas": Sig, "props": props, "sizes": sizes, "clean": clean, "info": info}


def latent_draw(rng, n, p, shape="normal", par=None):
    """Unit-covariance latent vectors (the covariance of every shape is the identity)."""
    if shape == "normal":
        return rng.standard_normal((n, p))
    if shape == "t":
        nu = float(par)
        g = rng.chisquare(nu, size=(n, 1)) / nu
        return rng.standard_normal((n, p)) / np.sqrt(g) * np.sqrt((nu - 2.0) / nu)
    if shape == "laplace":
        return rng.laplace(0.0, 1.0 / np.sqrt(2.0), size=(n, p))
    if shape == "uniform_ellipsoid":
        g = rng.standard_normal((n, p))
        g /= np.linalg.norm(g, axis=1, keepdims=True)
        r = rng.random((n, 1)) ** (1.0 / p)
        return g * r * np.sqrt(p + 2.0)
    if shape == "skew":  # centred, unit-variance exponential minus 1
        return rng.exponential(1.0, size=(n, p)) - 1.0
    raise ValueError(shape)


def add_extra(X, y, ex, block, rep):
    """Append an extra column declared by a dict ex (E08 / E03 controls)."""
    kind = ex["kind"]
    n = X.shape[0]
    rng = rng_of("extra", block, rep, kind, ex.get("tag", ""))
    if kind == "constant":
        col = np.full(n, float(ex.get("value", 7.0)))
    elif kind == "bernoulli_indep":  # fixed count of ones, independent of the group
        k = int(round(ex["prob"] * n))
        col = np.zeros(n)
        col[rng.permutation(n)[:k]] = 1.0
    elif kind == "bernoulli_info":  # per-group fixed counts
        col = np.zeros(n)
        for i, pr in enumerate(ex["probs"]):
            idx = np.flatnonzero(y == i)
            k = int(round(pr * idx.size))
            col[rng.permutation(idx)[:k]] = 1.0
    elif kind == "bernoulli_matched":  # same marginal count as the informative column, no signal
        col = np.zeros(n)
        k = int(sum(round(pr * np.sum(y == i)) for i, pr in enumerate(ex["probs"])))
        col[rng.permutation(n)[:k]] = 1.0
    elif kind == "transition":  # mostly zeros, distinct continuous perturbations of size tau
        base = np.zeros(n)
        k = int(round(ex["prob"] * n))
        base[rng.permutation(n)[:k]] = 1.0
        jitter = (np.arange(n) + 1.0) / n          # distinct, no ties, predefined
        jitter = rng.permutation(jitter)
        col = base + ex["tau"] * jitter * (base == 0)
    elif kind == "irrelevant":  # same distribution in every group
        col = rng.standard_normal(n) * float(ex["sd"])
    elif kind == "duplicate":  # exact copies of every column, q times in total
        return np.tile(X, (1, int(ex["q"]))), {}
    elif kind == "copy_noise":
        j = int(ex.get("col", 0))
        col = X[:, j] + rng.standard_normal(n) * float(ex["sd"])
    else:
        raise ValueError(kind)
    return np.column_stack([X, col]), {}


def contaminate(X, y, cond, block, rep):
    """Replace a fraction of objects by contaminants (label -1 kept only for the mask)."""
    c = cond["contamination"]
    frac, kind = float(c["frac"]), c["kind"]
    n, p = X.shape
    k = int(round(frac * n))
    rng = rng_of("contam", block, rep, kind, frac)
    if k == 0:
        return X, y, np.ones(n, bool)
    idx = rng.permutation(n)[:k]
    box = np.asarray(c["box"], float)  # [[lo, hi] per dimension], from population parameters
    if kind == "uniform":
        Xc = rng.uniform(box[:, 0], box[:, 1], size=(k, p))
    elif kind == "directional":
        Xc = np.column_stack([rng.uniform(box[0, 1], box[0, 1] + (box[0, 1] - box[0, 0]), k)] +
                             [rng.uniform(box[j, 0], box[j, 1], k) for j in range(1, p)])
    elif kind == "localized":
        Xc = np.asarray(c["point"], float) + rng.standard_normal((k, p)) * np.asarray(c["spread"], float)
    else:
        raise ValueError(kind)
    X = X.copy()
    X[idx] = Xc
    clean = np.ones(n, bool)
    clean[idx] = False
    return X, y, clean


def permute_dependence(X, y, dep, block, rep):
    """E07: within each generating group, reorder column `col` to create positive,
    negative or permuted association with column `ref`. Marginal values per group (and
    hence globally) are preserved exactly."""
    X = X.copy()
    col, ref, mode = int(dep["col"]), int(dep["ref"]), dep["mode"]
    rng = rng_of("dep", block, rep, mode)
    for i in np.unique(y):
        idx = np.flatnonzero(y == i)
        vals = np.sort(X[idx, col])
        order = np.argsort(X[idx, ref], kind="stable")
        if mode == "positive":
            X[idx[order], col] = vals
        elif mode == "negative":
            X[idx[order], col] = vals[::-1]
        elif mode == "permuted":
            X[idx, col] = rng.permutation(vals)
        elif mode == "original":
            pass
        else:
            raise ValueError(mode)
    return X


def transform(X, tr):
    kind = tr["kind"]
    if kind == "rotate":
        return X @ rotation(tr["theta"]).T
    if kind == "scale_global":
        return X * float(tr["s"])
    if kind == "scale_one":
        X = X.copy()
        X[:, int(tr.get("col", 0))] *= float(tr["s"])
        return X
    if kind == "translate":
        return X + np.asarray(tr["shift"], float)
    if kind == "permute_cols":
        return X[:, list(tr["order"])]
    if kind == "preprocess":
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
        name = tr["name"]
        if name == "standard":
            return StandardScaler().fit_transform(X)
        if name == "robust":
            return RobustScaler().fit_transform(X)
        if name == "minmax":
            return MinMaxScaler().fit_transform(X)
        if name == "pca_whiten":
            return PCA(n_components=X.shape[1], whiten=True, svd_solver="full").fit_transform(X)
        raise ValueError(name)
    raise ValueError(kind)
