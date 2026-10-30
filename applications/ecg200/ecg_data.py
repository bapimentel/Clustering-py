"""ECG200: 200 heartbeats (file labels: '1' = myocardial infarction, n=67; '2' = normal, n=133), 96 samples each.
Preprocessing as in the paper: z-score per sample and the first five principal components."""
import os, numpy as np
from config import DATA
def read_ucr_csv(fn, sep=','):
    A = np.loadtxt(fn, delimiter=sep)
    return A[:, 1:], A[:, 0].astype(int).astype(str)
def load_ecg(npc=5):
    a = read_ucr_csv(os.path.join(DATA, 'ECG200_TRAIN')); b = read_ucr_csv(os.path.join(DATA, 'ECG200_TEST'))
    X = np.vstack([a[0], b[0]]); ys = np.concatenate([a[1], b[1]])
    y = np.array([0 if v == '1' else 1 for v in ys])   # 0 = myocardial infarction (MI), 1 = normal
    mu = X.mean(0); sd = X.std(0); Z = (X - mu) / sd
    zm = Z.mean(0); _, s, Vt = np.linalg.svd(Z - zm, full_matrices=False)
    P = Z @ Vt[:npc].T
    return X, y, P, mu, sd, Vt[:npc], s
