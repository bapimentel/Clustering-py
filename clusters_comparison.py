"""Standalone comparison of FCM, MFCM, GK and a proposed iterative method on 2-D data.

This script does not use methods/: it has its own short implementations of
    fcm_euclidean          FCM with the Euclidean distance
    mfcm_per_feature       MFCM (one membership per cluster and per variable)
    gk_fcm                 Gustafson-Kessel
    proposed_iterative     MFCM with the Mahalanobis distance + a Fisher criterion
and runs them on ten synthetic 2-D datasets with three classes of different
difficulty. Every output goes to results/clusters_comparison/ (next to this file):
    synthetic_3class/<name>.csv   the generated datasets
    <name>.png                    the four partitions of each dataset (saved, never shown)
    results_3class.xlsx           ARI, NMI and Silhouette of every method and dataset
"""
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, make_classification, make_moons, make_circles
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score


# Output folder, next to this file.
RESULTS_DIR = Path(__file__).resolve().parent / "results" / "clusters_comparison"


# ============================================================
# EXTRA PART: 10 2-D datasets with 3 classes (different difficulty levels)
# ============================================================
def generate_3class_datasets(outdir=RESULTS_DIR / "synthetic_3class", n_samples=600, random_state=42):
    np.random.seed(random_state)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    datasets = {}

    # 1. Easy: well separated
    X1, y1 = make_blobs(n_samples=n_samples, centers=[(0,0),(5,5),(-5,5)], cluster_std=0.6)
    datasets["easy_separated"] = (X1, y1)

    # 2. Medium: moderate correlation
    cov2 = [[1,0.8],[0.8,1]]
    X2a = np.random.multivariate_normal([0,0], cov2, n_samples//3)
    X2b = np.random.multivariate_normal([3,3], cov2, n_samples//3)
    X2c = np.random.multivariate_normal([-3,3], cov2, n_samples//3)
    X2 = np.vstack([X2a,X2b,X2c])
    y2 = np.array([0]*(n_samples//3)+[1]*(n_samples//3)+[2]*(n_samples//3))
    datasets["medium_correlated"] = (X2,y2)

    # 3. Hard: strong overlap
    cov3 = [[1,0.9],[0.9,1]]
    X3a = np.random.multivariate_normal([0,0], cov3, n_samples//3)
    X3b = np.random.multivariate_normal([2,2], cov3, n_samples//3)
    X3c = np.random.multivariate_normal([4,4], cov3, n_samples//3)
    X3 = np.vstack([X3a,X3b,X3c])
    y3 = np.array([0]*(n_samples//3)+[1]*(n_samples//3)+[2]*(n_samples//3))
    datasets["hard_overlap"] = (X3,y3)

    # 4. Triangular
    X4, y4 = make_blobs(n_samples=n_samples, centers=[(0,0),(4,0),(2,3.5)], cluster_std=0.7)
    datasets["triangular"] = (X4,y4)

    # 5. Diagonal line, high correlation
    cov5 = [[1,0.95],[0.95,1]]
    X5a = np.random.multivariate_normal([0,0], cov5, n_samples//3)
    X5b = np.random.multivariate_normal([3,3], cov5, n_samples//3)
    X5c = np.random.multivariate_normal([6,6], cov5, n_samples//3)
    X5 = np.vstack([X5a,X5b,X5c])
    y5 = np.array([0]*(n_samples//3)+[1]*(n_samples//3)+[2]*(n_samples//3))
    datasets["linear_diag"] = (X5,y5)

    # 6. Circular
    angle = np.linspace(0,2*np.pi,n_samples//3)
    r = 2+0.2*np.random.randn(n_samples//3)
    X6a = np.c_[r*np.cos(angle), r*np.sin(angle)]
    X6b = X6a+np.array([4,4])
    X6c = X6a+np.array([-4,4])
    X6 = np.vstack([X6a,X6b,X6c])
    y6 = np.array([0]*(n_samples//3)+[1]*(n_samples//3)+[2]*(n_samples//3))
    datasets["circular"] = (X6,y6)

    # 7. Vertical
    cov7 = [[1,0.85],[0.85,1]]
    X7a = np.random.multivariate_normal([0,0], cov7, n_samples//3)
    X7b = np.random.multivariate_normal([0,3], cov7, n_samples//3)
    X7c = np.random.multivariate_normal([0,6], cov7, n_samples//3)
    X7 = np.vstack([X7a,X7b,X7c])
    y7 = np.array([0]*(n_samples//3)+[1]*(n_samples//3)+[2]*(n_samples//3))
    datasets["vertical"] = (X7,y7)

    # 8. Asymmetric
    X8, y8 = make_blobs(n_samples=n_samples, centers=[(0,0),(2,5),(-4,4)],
                        cluster_std=[0.4,1.2,2.0])
    datasets["asymmetric"] = (X8,y8)

    # 9. Very close and correlated
    cov9 = [[0.5,0.45],[0.45,0.5]]
    X9a = np.random.multivariate_normal([0,0], cov9, n_samples//3)
    X9b = np.random.multivariate_normal([1,1], cov9, n_samples//3)
    X9c = np.random.multivariate_normal([2,2], cov9, n_samples//3)
    X9 = np.vstack([X9a,X9b,X9c])
    y9 = np.array([0]*(n_samples//3)+[1]*(n_samples//3)+[2]*(n_samples//3))
    datasets["close_correlated"] = (X9,y9)

    # 10. Unbalanced
    X10, y10 = make_blobs(n_samples=n_samples, centers=[(0,0),(10,0),(0,10)],
                          cluster_std=[0.5,2.5,1.0])
    datasets["unbalanced"] = (X10,y10)

    # Save as CSV
    for name, (X,y) in datasets.items():
        df = pd.DataFrame(X, columns=["x1","x2"])
        df["label"] = y
        df.to_csv(outdir / f"{name}.csv", index=False)

    print(f"10 CSV files saved to '{outdir}/'")
    return datasets



# ========================
# Euclidean FCM
# ========================
def fcm_euclidean(X, c=2, m=2, max_iter=150, tol=1e-5, seed=0):
    np.random.seed(seed)
    n, p = X.shape
    U = np.random.dirichlet(np.ones(c), size=n)
    for _ in range(max_iter):
        um = U**m
        C = (um.T @ X) / um.sum(axis=0)[:, None]
        dist = np.zeros((n, c))
        for i in range(c):
            dist[:, i] = np.linalg.norm(X - C[i], axis=1)**2
        dist = np.clip(dist, 1e-12, None)
        tmp = dist[:, :, None] / dist[:, None, :]
        U_new = 1.0 / tmp.sum(axis=2)
        if np.linalg.norm(U_new - U) < tol:
            break
        U = U_new
    return U, C


# ========================
# MFCM per variable
# ========================
def mfcm_per_feature(X, c=2, m=2, max_iter=150, tol=1e-5, seed=0):
    np.random.seed(seed)
    n, p = X.shape
    U = np.random.dirichlet(np.ones(c*p), size=n).reshape(n, c, p)
    for _ in range(max_iter):
        um = U**m
        Y = np.zeros((c, p))
        for i in range(c):
            for j in range(p):
                num = (um[:, i, j] * X[:, j]).sum()
                den = um[:, i, j].sum() + 1e-12
                Y[i, j] = num / den
        D = np.zeros((n, c, p))
        for i in range(c):
            for j in range(p):
                D[:, i, j] = (X[:, j] - Y[i, j])**2
        D = np.clip(D, 1e-12, None)
        U_new = np.zeros_like(U)
        for j in range(p):
            for i in range(c):
                denom = np.sum((D[:, i, j][:, None] / D[:, :, j])**(1/(m-1)), axis=1)
                U_new[:, i, j] = 1.0 / denom
        if np.linalg.norm(U_new - U) < tol:
            break
        U = U_new
    return U, Y


# ========================
# MFCM Mahalanobis (base)
# ========================
def mfcm_mahalanobis_multivar_psd(X, c=2, m=2, lambda_fixed=0.25, max_iter=200, tol=1e-6, seed=0):
    np.random.seed(seed)
    n, p = X.shape
    U = np.random.dirichlet(np.ones(c), size=n)
    for _ in range(max_iter):
        um = U**m
        C = (um.T @ X) / um.sum(axis=0)[:, None]
        covs = []
        for i in range(c):
            Xm = X - C[i]
            Si = (um[:, i][:, None] * Xm).T @ Xm / (um[:, i].sum() + 1e-12)
            Si = (1 - lambda_fixed) * Si + lambda_fixed * np.eye(p)
            covs.append(Si)
        dist = np.zeros((n, c))
        for i in range(c):
            invSi = np.linalg.inv(covs[i])
            Xm = X - C[i]
            dist[:, i] = np.sum(Xm @ invSi * Xm, axis=1)
        dist = np.clip(dist, 1e-12, None)
        tmp = dist[:, :, None] / dist[:, None, :]
        U_new = 1.0 / tmp.sum(axis=2)
        if np.linalg.norm(U_new - U) < tol:
            break
        U = U_new
    return U, C


# ========================
# Gustafson-Kessel FCM
# ========================
def gk_fcm(X, c=2, m=2, max_iter=150, tol=1e-5, seed=0, lambda_fixed=0.0):
    np.random.seed(seed)
    n, p = X.shape
    U = np.random.dirichlet(np.ones(c), size=n)
    for _ in range(max_iter):
        um = U**m
        C = (um.T @ X) / um.sum(axis=0)[:, None]
        dist = np.zeros((n, c))
        for i in range(c):
            Xm = X - C[i]
            Si = (um[:, i][:, None] * Xm).T @ Xm / (um[:, i].sum() + 1e-12)
            Si = (1 - lambda_fixed) * Si + lambda_fixed * np.eye(p)
            detSi = np.linalg.det(Si)
            if detSi <= 0:
                Si = np.eye(p)
                detSi = 1.0
            Si = Si / (detSi**(1/p))
            invSi = np.linalg.inv(Si)
            dist[:, i] = np.sum(Xm @ invSi * Xm, axis=1)
        dist = np.clip(dist, 1e-12, None)
        tmp = dist[:, :, None] / dist[:, None, :]
        U_new = 1.0 / tmp.sum(axis=2)
        if np.linalg.norm(U_new - U) < tol:
            break
        U = U_new
    return U, C


# ========================
# Proposed iterative method
# ========================
def _regularize_cov(S, lam):
    p = S.shape[0]
    return (1 - lam) * S + lam * np.eye(p)

def _fisher_direction(X, U, C, m=2.0, eps=1e-6):
    n, p = X.shape
    c = C.shape[0]
    Um = U**m
    w = Um.sum(axis=0)
    mu = X.mean(axis=0)
    Sb = np.zeros((p, p))
    for i in range(c):
        d = (C[i] - mu).reshape(-1, 1)
        Sb += w[i] * (d @ d.T)
    Sw = np.zeros((p, p))
    for i in range(c):
        Xm = X - C[i]
        Wi = Um[:, i][:, None]
        Si = (Xm * Wi).T @ Xm / (Wi.sum() + 1e-12)
        Sw += Si
    Sw += eps * np.trace(Sw) / (p + 1e-12) * np.eye(p)
    vals, vecs = np.linalg.eig(np.linalg.pinv(Sw) @ Sb)
    v = vecs[:, np.argmax(vals.real)].real
    v /= (np.linalg.norm(v) + 1e-12)
    fisher = (v @ Sb @ v) / (v @ Sw @ v + 1e-12)
    return v, fisher

def mfcm_mahalanobis_with_init(X, U_init, m=2.0, lam=0.25, max_iter=50, tol=1e-6):
    U = U_init.copy()
    n, p = X.shape
    c = U.shape[1]
    for _ in range(max_iter):
        Um = U**m
        C = (Um.T @ X) / (Um.sum(axis=0)[:, None] + 1e-12)
        covs = []
        for i in range(c):
            Xm = X - C[i]
            Si = (Um[:, i][:, None] * Xm).T @ Xm / (Um[:, i].sum() + 1e-12)
            Si = _regularize_cov(Si, lam)
            covs.append(Si)
        D = np.empty((n, c))
        for i in range(c):
            invSi = np.linalg.inv(covs[i])
            Xm = X - C[i]
            D[:, i] = np.sum(Xm @ invSi * Xm, axis=1)
        D = np.clip(D, 1e-12, None)
        num = D[:, :, None]
        den = D[:, None, :]
        U_new = 1.0 / np.sum((num / den) ** (1.0 / (m - 1.0)), axis=2)
        if np.linalg.norm(U_new - U) < tol:
            U = U_new
            break
        U = U_new
    return U, C, covs

def proposed_iterative(X, c=3, m=2.0, lam=0.05, beta=0.1,
                       max_outer=20, inner_iters=40, tol=1e-5, seed=0):
    rng = np.random.default_rng(seed)
    n, p = X.shape
    U = rng.dirichlet(np.ones(c), size=n)
    v, _ = _fisher_direction(X, U, X.mean(axis=0)[None, :], m=m)
    L_prev = np.inf

    for it in range(max_outer):
        # MFCM-Mahalanobis step
        U, C, covs = mfcm_mahalanobis_with_init(
            X, U, m=m, lam=lam,
            max_iter=inner_iters, tol=tol
        )

        # Fisher direction
        v, fisher_val = _fisher_direction(X, U, C, m=m)

        # Combined criterion
        L = np.sum(U**m) - beta * fisher_val

        # Print the value of the criterion
        # print(f"Iter {it+1:02d} | Criterion L = {L:.6f} | Fisher = {fisher_val:.6f}")

        # Check convergence
        if abs(L_prev - L) < tol:
            print(">>> Converged!")
            break
        L_prev = L

    labels = np.argmax(U, axis=1)
    return labels, U, C, covs, v



# ========================
# Synthetic data
# ========================
def make_gaussians_two_clusters(rho=0.9, mean_shift=(0,2.0), n=600, seed=0):
    np.random.seed(seed)
    cov = [[1, rho], [rho, 1]]
    mean1 = [0, 0]
    mean2 = [0, mean_shift[1]]
    X1 = np.random.multivariate_normal(mean1, cov, n//2)
    X2 = np.random.multivariate_normal(mean2, cov, n//2)
    X = np.vstack([X1, X2])
    y = np.array([0]*(n//2) + [1]*(n//2))
    return X, y

def make_gaussians_three_clusters(rho=0.9, mean_shift=(0,2.0), n=900, seed=0):
    np.random.seed(seed)
    cov = [[1, rho], [rho, 1]]
    mean1 = [0, 0]
    mean2 = [0, mean_shift[1]]
    mean3 = [0, 2*mean_shift[1]]
    X1 = np.random.multivariate_normal(mean1, cov, n//3)
    X2 = np.random.multivariate_normal(mean2, cov, n//3)
    X3 = np.random.multivariate_normal(mean3, cov, n//3)
    X = np.vstack([X1, X2, X3])
    y = np.array([0]*(n//3) + [1]*(n//3) + [2]*(n//3))
    return X, y





def plot_results(X, y_true, results_dict, centroids_dict=None, title="", save_path=None):
    """
    X: 2-D data (n x 2)
    y_true: true labels (optional, not used here)
    results_dict: { "method": labels }
    centroids_dict: { "method": C } (optional)
    save_path: where the figure is saved (and then closed, so no window stops the run);
               without it, the figure is returned
    """
    methods = list(results_dict.keys())
    n_methods = len(methods)

    fig, axes = plt.subplots(1, n_methods, figsize=(4*n_methods, 4), sharex=True, sharey=True)
    if n_methods == 1:
        axes = [axes]

    for ax, method in zip(axes, methods):
        labels = results_dict[method]
        ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=20, alpha=0.7)
        if centroids_dict and method in centroids_dict:
            C = centroids_dict[method]
            ax.scatter(C[:, 0], C[:, 1], c="red", marker="x", s=100, linewidths=2)
        ax.set_title(method)
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    if save_path is None:
        return fig
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Figure saved to {save_path}")



# ========================
# General runner
# ========================
def run_on_datasets(dataset_dir=None, synthetic=False, n_clusters=3, max_files=20, seed=0):
    results = []
    datasets = []
    if synthetic:
        if n_clusters == 2:
            datasets.append(("synthetic_2clusters", *make_gaussians_two_clusters(rho=0.9, mean_shift=(0,2.0), n=600, seed=seed)))
        elif n_clusters == 3:
            datasets.append(("synthetic_3clusters", *make_gaussians_three_clusters(rho=0.8, mean_shift=(0,1.50), n=900, seed=seed)))
    else:
        dataset_dir = Path(dataset_dir)
        for file in sorted(dataset_dir.glob("*.csv"))[:max_files]:
            df = pd.read_csv(file)
            if df.shape[1] > 1:
                X = df.iloc[:, :-1].values
                y = df.iloc[:, -1].values
            else:
                X = df.values
                y = None
            datasets.append((file.name, X, y))

    for name, X, y_true in datasets:
        print(f"\nRunning on dataset: {name}")
        Xz = StandardScaler().fit_transform(X)

        # --- FCM
        U_fcm, _ = fcm_euclidean(Xz, c=n_clusters, seed=seed)
        labels_fcm = U_fcm.argmax(1)

        # --- MFCM
        U_mfcm, _ = mfcm_per_feature(Xz, c=n_clusters, seed=seed)
        labels_mfcm = U_mfcm.mean(axis=2).argmax(1)

        # --- GK
        U_gk, _ = gk_fcm(Xz, c=n_clusters, seed=seed)
        labels_gk = U_gk.argmax(1)

        # --- Proposed iterative method
        labels_prop_iter, _, _, _, _ = proposed_iterative(Xz, c=n_clusters, seed=seed)

        for method, labels in [
            ("FCM", labels_fcm),
            ("MFCM", labels_mfcm),
            ("GK", labels_gk),
            ("Proposed-Iterative", labels_prop_iter)
        ]:
            if labels is None or len(labels) == 0:
                ari = nmi = sil = None
            else:
                ari = adjusted_rand_score(y_true, labels) if y_true is not None else None
                nmi = normalized_mutual_info_score(y_true, labels) if y_true is not None else None
                sil = silhouette_score(Xz, labels) if len(set(labels)) > 1 else None
            results.append({
                "dataset": name,
                "method": method,
                "ARI": ari,
                "NMI": nmi,
                "Silhouette": sil
            })


        # For 2-D data, plot the comparison
        if X.shape[1] == 2:
            results_dict = {
                "FCM": labels_fcm,
                "MFCM": labels_mfcm,
                "GK": labels_gk,
                "Proposed-Iterative": labels_prop_iter
            }
            # centroids_dict = {
            #     "FCM": _,
            #     "MFCM": None,  # no global centroid
            #     "GK": _,
            #     "Proposed-Iterative": None
            # }
            plot_results(Xz, y_true, results_dict, title=f"Clusters - {name}",
                         save_path=RESULTS_DIR / f"{Path(name).stem}.png")


    return pd.DataFrame(results)


# ========================
# Example run
# ========================
if __name__ == "__main__":
    # Run on generated Gaussian data
    # res_synth = run_on_datasets(synthetic=True, n_clusters=3, seed=42)
    # print(res_synth)
    # res_synth.to_excel(RESULTS_DIR / "results.xlsx", sheet_name="Results", index=False)

    data_dir = RESULTS_DIR / "synthetic_3class"
    generate_3class_datasets(data_dir)
    res_3c = run_on_datasets(dataset_dir=data_dir, synthetic=False, n_clusters=3, seed=42)
    print(res_3c)
    res_3c.to_excel(RESULTS_DIR / "results_3class.xlsx", sheet_name="Results", index=False)
    print(f"Results saved to {RESULTS_DIR / 'results_3class.xlsx'}")
