import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, make_classification, make_moons, make_circles
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score



# ============================================================
# PARTE 1: Gerar 20 datasets artificiais (em CSV)
# ============================================================
def gerar_datasets(outdir="dados_reais"):
    np.random.seed(42)
    outdir = Path(outdir)
    outdir.mkdir(exist_ok=True)

    # 1-5: Blobs (clusters gaussianos simples)
    for i in range(5):
        X, y = make_blobs(
            n_samples=600,
            n_features=2,
            centers=3 + i % 3 + 1,
            cluster_std=1.0 + 0.2 * i,
            random_state=42 + i
        )
        df = pd.DataFrame(X, columns=["x1", "x2"])
        df["label"] = y
        df.to_csv(outdir / f"blobs_{i+1}.csv", index=False)

    # 6-10: Classificação linear/não-linear
    for i in range(5):
        X, y = make_classification(
            n_samples=800,
            n_features=4,
            n_informative=3,
            n_redundant=0,
            n_repeated=0,
            n_classes=3,
            random_state=100 + i
        )
        df = pd.DataFrame(X, columns=[f"f{j}" for j in range(1, 5)])
        df["label"] = y
        df.to_csv(outdir / f"classification_{i+1}.csv", index=False)

    # 11-13: Moons
    for i in range(3):
        X, y = make_moons(n_samples=600, noise=0.05 + 0.02 * i, random_state=200 + i)
        df = pd.DataFrame(X, columns=["x1", "x2"])
        df["label"] = y
        df.to_csv(outdir / f"moons_{i+1}.csv", index=False)

    # 14-16: Círculos
    for i in range(3):
        X, y = make_circles(n_samples=600, noise=0.05 + 0.02 * i, factor=0.5, random_state=300 + i)
        df = pd.DataFrame(X, columns=["x1", "x2"])
        df["label"] = y
        df.to_csv(outdir / f"circles_{i+1}.csv", index=False)

    # 17-20: Gaussianos correlacionados
    for i in range(4):
        mean = [0, i * 2]
        cov = [[1, 0.8], [0.8, 1]]
        X1 = np.random.multivariate_normal(mean, cov, 300)
        X2 = np.random.multivariate_normal([mean[0] + 2, mean[1] + 2], cov, 300)
        X = np.vstack([X1, X2])
        y = np.array([0] * 300 + [1] * 300)
        df = pd.DataFrame(X, columns=["x1", "x2"])
        df["label"] = y
        df.to_csv(outdir / f"correlated_{i+1}.csv", index=False)

    print("✅ 20 arquivos CSV salvos em 'dados_reais/'")






# ========================
# FCM Euclidiano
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
# MFCM por variável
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
# Gustafson–Kessel FCM
# ========================
def gk_fcm(X, c=2, m=2, max_iter=150, tol=1e-5, seed=0, lambda_fixed=0.25):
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
# Proposto Fisher multi
# ========================
def proposto_fisher_multi(X, c=3, m=2.0, lambda_fixed=0.25, seed=0):
    rng = np.random.default_rng(seed)
    n, p = X.shape
    X_mean, X_std = X.mean(axis=0), X.std(axis=0)
    Xz = (X - X_mean) / X_std
    U, Cz = mfcm_mahalanobis_multivar_psd(Xz, c=c, m=m, lambda_fixed=lambda_fixed, max_iter=200, tol=1e-6, seed=seed)
    C = Cz * X_std + X_mean
    Um = U**m
    w_i = Um.sum(axis=0)
    mu_global = X.mean(axis=0)
    Sb = np.zeros((p,p))
    for i in range(c):
        diff = (C[i] - mu_global).reshape(-1,1)
        Sb += w_i[i] * (diff @ diff.T)
    Sw = np.zeros((p,p))
    for i in range(c):
        Xm = X - C[i]
        Wi = Um[:, i][:, None]
        Si = (Xm * Wi).T @ Xm / (Wi.sum() + 1e-12)
        Sw += Si
    Sw += 1e-6 * np.trace(Sw)/p * np.eye(p)
    vals, vecs = np.linalg.eig(np.linalg.pinv(Sw) @ Sb)
    v = vecs[:, np.argmax(vals.real)].real
    v = v / (np.linalg.norm(v) + 1e-12)
    z = X @ v
    z_centers = C @ v
    order = np.argsort(z_centers)
    zc_sorted = z_centers[order]
    thresholds = [(zc_sorted[i] + zc_sorted[i+1]) / 2.0 for i in range(c-1)]
    y_pred = np.zeros(n, dtype=int)
    for k, zk in enumerate(z):
        placed = False
        for j, thr in enumerate(thresholds):
            if zk < thr:
                y_pred[k] = order[j]
                placed = True
                break
        if not placed:
            y_pred[k] = order[-1]
    return y_pred, C, v, thresholds, U

# ========================
# Dados sintéticos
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

# ========================
# Runner geral
# ========================
def run_on_datasets(dataset_dir=None, synthetic=False, n_clusters=3, max_files=20, seed=0):
    results = []

    datasets = []
    if synthetic:
        if n_clusters == 2:
            datasets.append(("synthetic_2clusters", *make_gaussians_two_clusters(rho=0.9, mean_shift=(0,2.0), n=600, seed=seed)))
        elif n_clusters == 3:
            datasets.append(("synthetic_3clusters", *make_gaussians_three_clusters(rho=0.9, mean_shift=(0,3.0), n=900, seed=seed)))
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
        print(f"\nRodando no dataset: {name}")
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

        # --- Proposto-Fisher
        if n_clusters >= 2:
            labels_prop, _, _, _, _ = proposto_fisher_multi(X, c=n_clusters, seed=seed)
        else:
            labels_prop = None

        for method, labels in [
            ("FCM", labels_fcm),
            ("MFCM", labels_mfcm),
            ("GK", labels_gk),
            ("Proposto-Fisher", labels_prop if labels_prop is not None else [])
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
    return pd.DataFrame(results)

# ========================
# Exemplo de execução
# ========================
if __name__ == "__main__":
    # Rodar em sintéticos
    res_synth = run_on_datasets(synthetic=True, n_clusters=3, seed=42)
    print(res_synth)

    # Rodar em reais
    # gerar_datasets("dados_reais")
    # res_real = run_on_datasets(dataset_dir="dados_reais", synthetic=False, n_clusters=3, seed=42)
    # print(res_real)
    # res_real.to_excel('resultados.xlsx', sheet_name="Resultados", index=False)
