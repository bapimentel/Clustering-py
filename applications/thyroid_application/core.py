"""
Application: functional states of the thyroid (Coomans et al., 1983; UCI 'new-thyroid') with IMFCM.

Data, standardization, fitting of the methods, third-derivative rule with an admissibility criterion,
interpretation (a_ij, CTR, COR) and measures of coherence with the physiology described in the literature.
"""
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

APP_DIR = Path(__file__).resolve().parent
REPO_DIR = APP_DIR.parent.parent  # applications/<app>/ -> repository root
RAW_DIR = APP_DIR / "data" / "raw"
RESULTS_DIR = APP_DIR / "results"
TAB_DIR = RESULTS_DIR / "tables"
FIG_DIR = RESULTS_DIR / "figures"

sys.path.insert(0, str(REPO_DIR))
from methods import IMFCM2 as imfcm2_mod  # noqa: E402
from methods.FCM import FCM  # noqa: E402
from methods.FCM_D import FCM_D  # noqa: E402
from methods.FCM_MFCM import FCM_MFCM  # noqa: E402
from methods.FCM_S import FCM_S  # noqa: E402
from methods.FCM_WD import FCM_WD  # noqa: E402
from methods.GK import GK  # noqa: E402
from methods.MFCM import MFCM  # noqa: E402
from metrics import FR_Index  # noqa: E402

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/thyroid-disease/{}"
FEATURES = ["T3resin", "T4", "T3", "TSH", "dTSH"]
LABELS = {"T3resin": "Binding test (T3-resin)", "T4": "Total T4", "T3": "Total T3", "TSH": "Basal TSH",
          "dTSH": "TSH response to TRH"}
LOGGED = ["T3", "TSH", "dTSH"]  # strong skewness; TSH is analyzed on the log scale (NACB)
STATES = {1: "Euthyroid", 2: "Hyperthyroid", 3: "Hypothyroid"}
M_GRID = [1.1, 1.3, 1.5, 1.7, 2.0, 2.2, 2.5, 2.7, 3.0, 3.2, 3.5, 3.7, 4.0, 4.3, 4.5, 4.7, 5.0]
SEED, N_REP, N_REP_RESAMPLE, K = 42, 100, 20, 3

# Signature expected from the physiology (sign of the deviation from the mean): hyperthyroidism with high
# T4 and T3, suppressed TSH and no response to TRH; primary hypothyroidism with low T4 and T3, high TSH and
# an exaggerated response to TRH. The binding test (T3resin) is left out (0): in this dataset its direction
# is the opposite of the classical resin uptake, and defining it from the data themselves would be circular.
EXPECTED = pd.DataFrame({
    "T3resin": [0, 0, 0], "T4": [0, +1, -1], "T3": [0, +1, -1], "TSH": [0, -1, +1], "dTSH": [0, -1, +1],
}, index=["Euthyroid", "Hyperthyroid", "Hypothyroid"])


# --------------------------------------------------------------------------- data
def download():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("new-thyroid.data", "new-thyroid.names"):
        dest = RAW_DIR / name
        if not dest.exists() or dest.stat().st_size == 0:
            subprocess.run(["curl.exe", "-sSfL", "-o", str(dest), URL.format(name)], check=True)


def load(log=True):
    df = pd.read_csv(RAW_DIR / "new-thyroid.data", header=None, names=["cls"] + FEATURES)
    df["state"] = df["cls"].map(STATES)
    raw = df.copy()
    if log:
        for c in LOGGED:
            # the TSH response (dTSH) has negative values; shift it to the minimum + 0.1 before the log
            df[c] = np.log(df[c] - df[c].min() + 0.1)
    return df, raw


def standardize(df, features=FEATURES):
    return ((df[features] - df[features].mean()) / df[features].std()).to_numpy(float)


# --------------------------------------------------------------------------- methods
def pam(X, k, max_iter=100):
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    med = [int(np.argmin(D.sum(axis=1)))]
    for _ in range(1, k):
        gain = np.maximum(D[:, med].min(axis=1)[:, None] - D, 0).sum(axis=0)
        gain[med] = -np.inf
        med.append(int(np.argmax(gain)))
    med = np.array(med)
    cost = D[:, med].min(axis=1).sum()
    for _ in range(max_iter):
        best = (0.0, None, None)
        for i in range(k):
            others = np.delete(D[:, med], i, axis=1).min(axis=1)
            delta = np.minimum(others[:, None], D).sum(axis=0) - cost
            delta[med] = np.inf
            h = int(np.argmin(delta))
            if delta[h] < best[0] - 1e-9:
                best = (delta[h], i, h)
        if best[1] is None:
            break
        med[best[1]] = best[2]
        cost = D[:, med].min(axis=1).sum()
    return dict(labels=D[:, med].argmin(axis=1), centers=X[med])


def imfcm_fit_once(X, centers, m):
    """Same loop as methods.IMFCM2.IMFCM2, also returning the prototypes and the weights."""
    f = imfcm2_mod
    J = np.iinfo(np.int32).max
    P, A = f.initialize_prototypes(X, centers), f.initialize_weights(X, centers)
    U, Jbefore, count = None, J + 1.0, 0
    while abs(Jbefore - J) > 0.0001 and count < 100:
        count += 1
        D = f.update_distances(X, P, A, 1.0)
        U = f.update_membership(D, m)
        A = f.compute_aij(U)
        P = f.update_prototypes(X, U, m)
        Jbefore, J = J, f.update_criterion(U, D, m)
    memb = f.aggregate_matrix(U, np.ones((len(centers), X.shape[1])))
    return dict(J=float(J), U_list=U, memb=memb, labels=f.get_partition(memb), P=P, A=A, m=m)


def fit_imfcm(X, m, k=K, n_rep=N_REP, seed=SEED):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_rep):
        r = imfcm_fit_once(X, list(rng.choice(len(X), size=k, replace=False)), m)
        if best is None or r["J"] < best["J"]:
            best = r
    return best


COMPETITORS = {"FCM": FCM, "GK": GK, "MFCM": MFCM, "FCM-D": FCM_D, "FCM-S": FCM_S, "FCM-WD": FCM_WD,
               "FCM-MFCM": lambda X, c, m: FCM_MFCM(X, c, m, 0.5)}


def fit_competitor(name, X, m=2.0, k=K, n_rep=N_REP, seed=SEED):
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    best = None
    for _ in range(n_rep):
        c = [int(i) for i in rng.choice(len(X), size=k, replace=False)]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = COMPETITORS[name](X, c, m)
        except Exception:
            continue
        if np.isfinite(r[0]) and (best is None or r[0] < best[0]):
            best = r
    if best is None:
        return None
    memb = np.asarray(best[2], float)
    return dict(labels=np.argmax(memb, axis=1), memb=memb)


def fit_kmeans(X, k=K, n_rep=N_REP, seed=SEED):
    km = KMeans(n_clusters=k, n_init=n_rep, random_state=seed).fit(X)
    return dict(labels=km.labels_, centers=km.cluster_centers_)


# --------------------------------------------------------------------------- choice of k and m
def select_k(X, ks=range(2, 7), n_resamples=100, frac=0.8, seed=SEED):
    rng = np.random.default_rng(seed)
    n, rows = len(X), []
    for k in ks:
        together, sampled = np.zeros((n, n)), np.zeros((n, n))
        for _ in range(n_resamples):
            idx = rng.choice(n, size=int(frac * n), replace=False)
            lab = KMeans(n_clusters=k, n_init=10, random_state=int(rng.integers(1e9))).fit_predict(X[idx])
            together[np.ix_(idx, idx)] += lab[:, None] == lab[None, :]
            sampled[np.ix_(idx, idx)] += 1
        with np.errstate(invalid="ignore", divide="ignore"):
            v = (together / sampled)[np.triu_indices(n, 1)]
        v = v[np.isfinite(v)]
        rows.append({"k": k, "Silhouette (k-means)": silhouette_score(X, fit_kmeans(X, k, 20)["labels"]),
                     "Silhouette (PAM)": silhouette_score(X, pam(X, k)["labels"]),
                     "PAC": float(((v > 0.1) & (v < 0.9)).mean())})
    return pd.DataFrame(rows)


def first_peak(v, grid):
    for g in range(1, len(v) - 1):
        if v[g] > v[g - 1] and v[g] > v[g + 1]:
            return float(grid[g])
    return float(grid[int(np.argmax(v))])


def select_m(X, k=K, n_boot=30, n_rep=N_REP_RESAMPLE, seed=SEED, grid=M_GRID):
    """Rule of the paper: first peak of the third derivative of the mean J over bootstrap resamples."""
    rng = np.random.default_rng(seed)
    boots = [rng.choice(len(X), size=len(X), replace=True) for _ in range(n_boot)]
    J = np.array([[fit_imfcm(X[i], m, k, n_rep, seed + b)["J"] for b, i in enumerate(boots)] for m in grid])
    g = np.asarray(grid, float)
    Jbar = J.mean(axis=1)
    d1 = np.gradient(Jbar, g)
    d2 = np.gradient(d1, g)
    d3 = np.gradient(d2, g)
    return dict(grid=g, J=J, Jbar=Jbar, d1=d1, d2=d2, d3=d3,
                m1=first_peak(d1, g), m2=first_peak(d2, g), m3=first_peak(d3, g))


def distinct_prototypes(P, tol=0.25):
    D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))
    groups = []
    for i in range(len(P)):
        if not any(D[i, g] < tol for g in groups):
            groups.append(i)
    return len(groups)


def admissibility(X, k=K, grid=M_GRID, n_rep=N_REP_RESAMPLE, seed=SEED):
    """
    Extended admissibility criterion, computed only from the output of IMFCM:
    k distinct prototypes, no empty cluster, median of the largest membership between 1.5/k and 0.9
    (neither uniform nor crisp) and weights that are not concentrated (max a_ij < 0.5).
    """
    rows = []
    for m in grid:
        r = fit_imfcm(X, m, k, n_rep, seed)
        sizes = np.bincount(r["labels"], minlength=k)
        med = float(np.median(r["memb"].max(axis=1)))
        nd, amax = distinct_prototypes(r["P"]), float(r["A"].max())
        rows.append({"m": m, "Distinct prototypes": nd, "Empty clusters": int((sizes == 0).sum()),
                     "Median largest membership": med, "Max a_ij": amax,
                     "Admissible": bool(nd == k and (sizes > 0).all() and 1.5 / k < med < 0.9 and amax < 0.5)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- labeling and agreement
def match_states(labels, states, k=K):
    """Match each cluster to a state with the Hungarian assignment on the contingency table."""
    names = list(STATES.values())
    C = np.array([[np.sum((labels == c) & (states == s)) for s in names] for c in range(k)])
    r, c = linear_sum_assignment(-C)
    return {int(a): names[b] for a, b in zip(r, c)}


def agreement(labels, states, memb=None):
    mapping = match_states(labels, states)
    pred = np.array([mapping[int(l)] for l in labels])
    out = {"ARI": adjusted_rand_score(states, labels), "NMI": normalized_mutual_info_score(states, labels),
           "Accuracy (matched)": float(np.mean(pred == states))}
    if memb is not None:
        out["FR"] = float(FR_Index(memb, pd.factorize(states)[0]))  # FR_Index needs numeric labels
    return out, mapping, pred


def ordered(mat, mapping):
    """Rows reordered as Euthyroid, Hyperthyroid, Hypothyroid."""
    inv = {v: k for k, v in mapping.items()}
    return np.vstack([mat[inv[s]] for s in STATES.values()])


# --------------------------------------------------------------------------- coherence with the literature
def signature_agreement(profile, expected=EXPECTED):
    """Fraction of cells (state x test) in which the sign of the profile matches the expected one (ignores the 0s)."""
    mask = expected.to_numpy() != 0
    return float((np.sign(profile.to_numpy())[mask] == expected.to_numpy()[mask]).mean())


def class_statistics(Xdf, states):
    """On the clinical ground truth: |Cohen's d| of each state against the others and 1/SD (homogeneity) within the state."""
    d, homog = {}, {}
    for s in STATES.values():
        a, b = Xdf[states == s], Xdf[states != s]
        pooled = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
        d[s] = ((a.mean() - b.mean()) / pooled).abs()
        homog[s] = 1 / a.std()
    return pd.DataFrame(d).T, pd.DataFrame(homog).T


def rank_agreement(A, B):
    """Spearman correlation per row and over the whole table (all cells)."""
    rows = {i: spearmanr(A.loc[i], B.loc[i]).statistic for i in A.index}
    rows["All cells"] = spearmanr(A.to_numpy().ravel(), B.to_numpy().ravel()).statistic
    return pd.Series(rows)


# --------------------------------------------------------------------------- overlap and stability
def overlap_metrics(memb):
    s = np.sort(memb, axis=1)[:, ::-1]
    p = np.clip(memb, 1e-12, 1)
    ent = -(p * np.log(p)).sum(axis=1) / np.log(memb.shape[1])
    return dict(max_membership=s[:, 0], margin=s[:, 0] - s[:, 1], entropy=ent,
                median_max=float(np.median(s[:, 0])), frac_max_below_05=float((s[:, 0] < 0.5).mean()),
                frac_ambiguous=float((s[:, 0] - s[:, 1] < 0.1).mean()))


def bootstrap(X, ref, method, m=None, k=K, n_boot=200, seed=SEED):
    """Jaccard per cluster (clusterboot) and, for IMFCM, the bootstrap distribution of a_ij and CTR."""
    rng = np.random.default_rng(seed)
    n = len(X)
    jac, aris, A_b, CTR_b = np.zeros((n_boot, k)), np.zeros(n_boot), [], []
    for b in range(n_boot):
        idx = np.unique(rng.choice(n, size=n, replace=True))
        if method == "PAM":
            lb = pam(X[idx], k)["labels"]
        elif method == "k-means":
            lb = fit_kmeans(X[idx], k, 10, seed + b)["labels"]
        else:
            r = fit_imfcm(X[idx], m, k, N_REP_RESAMPLE, seed + b)
            lb = r["labels"]
            # align the clusters of the resample with the reference ones
            C = np.array([[np.sum((ref[idx] == a) & (lb == c)) for c in range(k)] for a in range(k)])
            _, perm = linear_sum_assignment(-C)
            ind = imfcm2_mod.compute_interpretation_indices(r["U_list"], X[idx], r["P"], m)
            A_b.append(r["A"][perm])
            CTR_b.append(ind["CTR_ij"][perm])
        r_ = ref[idx]
        aris[b] = adjusted_rand_score(r_, lb)
        for c in range(k):
            a = r_ == c
            jac[b, c] = max(((a & (lb == j)).sum() / (a | (lb == j)).sum()) for j in range(k)) if a.any() else np.nan
    return dict(jaccard=np.nanmean(jac, axis=0), ari=aris,
                A=np.array(A_b) if A_b else None, CTR=np.array(CTR_b) if CTR_b else None)
