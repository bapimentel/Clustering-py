import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold

# Versao de datasets.py restrita aos datasets reais.
# Diferencas em relacao ao original:
#   - Mantidos apenas os datasets reais (ids 4 a 22). Sinteticos (23 a 42),
#     o dataset de imagens (26) e o id 1 nao implementado foram removidos.
#   - O bloco fixo "if(temPCA): PCA(n_components=2)" de cada ramo foi removido.
#     O pre-processamento passou a ser centralizado e configuravel via o
#     parametro prep de selectDataset (ver contrato abaixo).
#   - O id 22 duplicado (Musk) era codigo inalcancavel no original e foi
#     retirado; permanece o Hiva Agnostic, que e o ramo efetivamente executado.

SEED = 42
PASTA_SCRIPT = Path(__file__).resolve().parent

# Datasets reais disponiveis. Edite esta lista para selecionar um subconjunto.
REAL_DATASETS = [4, 6, 7, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]


# ---------------------------------------------------------------------------
# Pre-processamento configuravel
#
# Contrato do parametro prep:
#   prep = None
#       Condicao "original": dados apenas limpos (ver etapa fixa abaixo),
#       sem escalonamento e sem PCA.
#   prep = {'scaler': s, 'variance': v, 'whiten': w}
#       'scaler'   in {None, 'standard', 'robust', 'yeojohnson'}
#       'variance' in {None, 0.90, 0.95, 0.99, 2}
#                   None -> sem PCA (espaco escalonado completo)
#                   float em (0, 1) -> PCA retendo essa fracao de variancia
#                   2 -> duas componentes (uso previsto: apenas visualizacao)
#       'whiten'   in {True, False}. So tem efeito quando ha PCA.
#
# Etapa fixa (aplicada a todas as condicoes, inclusive a "original"):
#   remocao de variaveis constantes (variancia zero). Identificadores ja sao
#   descartados no carregamento de cada dataset.
# ---------------------------------------------------------------------------

_SCALERS = {
    'standard': lambda: StandardScaler(),
    'robust': lambda: RobustScaler(quantile_range=(25, 75)),
    'yeojohnson': lambda: PowerTransformer(method='yeo-johnson', standardize=True),
}


def _scale_non_binary(X, kind):
    # Escalona apenas colunas continuas. Colunas com no maximo dois valores
    # distintos (binarias / indicadoras) sao mantidas intactas, evitando
    # distorcer categorias sob StandardScaler ou congeneres.
    scaler = _SCALERS[kind]()
    is_binary = np.array([len(np.unique(X[:, j])) <= 2 for j in range(X.shape[1])])
    if is_binary.all():
        return X
    Xc = X.copy()
    Xc[:, ~is_binary] = scaler.fit_transform(X[:, ~is_binary])
    return Xc


def _apply_prep(X, prep):
    X = np.asarray(X, dtype=float)

    # Etapa fixa: remocao de variaveis constantes.
    X = VarianceThreshold(0.0).fit_transform(X)

    if prep is None:
        return X

    scaler = prep.get('scaler')
    if scaler is not None:
        X = _scale_non_binary(X, scaler)

    variance = prep.get('variance')
    whiten = prep.get('whiten', False)
    if variance is not None:
        n_components = 2 if variance == 2 else variance
        X = PCA(n_components=n_components, whiten=whiten,
                random_state=SEED).fit_transform(X)

    return X


def selectDataset(id, prep=None):
    out = _load(id)
    out[0] = _apply_prep(out[0], prep)
    return out


# ---------------------------------------------------------------------------
# Carregamento dos datasets reais (logica preservada do original)
# ---------------------------------------------------------------------------

def _load(id):
    if id == 4:
        # Heart Statlog
        path = PASTA_SCRIPT / "datasets" / "heart-statlog.dat"
        dataset = pd.read_csv(path, sep=" ", header=None)
        dataset_ref = [x - 1 for x in dataset.iloc[:, -1].tolist()]

        columns = [dataset.columns[-1]]

        dataset_unlabeled = dataset.drop(columns, axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 2

        return [dataset_unlabeled, dataset_ref, nClusters, "Heart Statlog Dataset"]
    elif id == 6:
        # Ionosphere
        path = PASTA_SCRIPT / "datasets" / "ionosphere.data"
        dataset = pd.read_csv(path, sep=",", header=None)
        dataset_ref = [0 if x == 'g' else 1 for x in dataset.iloc[:, -1].tolist()]

        columns = dataset.columns[[-1]]
        dataset_unlabeled = dataset.drop(columns, axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 2

        return [dataset_unlabeled, dataset_ref, nClusters, "Ionosphere Dataset"]
    elif id == 7:
        # Liver Disorders
        path = PASTA_SCRIPT / "datasets" / "liver-disorders.data"
        dataset = pd.read_csv(path, sep=",", header=None)
        dataset_ref = [x - 1 for x in dataset.iloc[:, -1].tolist()]

        columns = [dataset.columns[-1]]

        dataset_unlabeled = dataset.drop(columns, axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 2

        return [dataset_unlabeled, dataset_ref, nClusters, "Liver Disorders Dataset"]
    elif id == 9:
        # Lymphography
        path = PASTA_SCRIPT / "datasets" / "lymphography.data"
        dataset = pd.read_csv(path, sep=",", header=None)
        dataset_ref = [x - 1 for x in dataset.iloc[:, 0].tolist()]

        columns = [dataset.columns[0]]

        dataset_unlabeled = dataset.drop(columns, axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 4

        return [dataset_unlabeled, dataset_ref, nClusters, "Lymphography Dataset"]
    elif id == 10:
        # Monk's Problem
        path = PASTA_SCRIPT / "datasets" / "monks-1.data"
        dataset = pd.read_csv(path, sep=" ", header=None)
        dataset_ref = dataset.iloc[:, 0].tolist()

        columns = dataset.columns[[0, -1]]

        dataset_unlabeled = dataset.drop(columns, axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 2

        return [dataset_unlabeled, dataset_ref, nClusters, "Monks Problem Dataset"]
    elif id == 11:
        # Sonar
        path = PASTA_SCRIPT / "datasets" / "sonar.data"
        dataset = pd.read_csv(path, sep=",", header=None)
        dataset_ref = [0 if x == 'R' else 1 for x in dataset.iloc[:, -1].tolist()]

        columns = [dataset.columns[-1]]
        dataset_unlabeled = dataset.drop(columns, axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 2

        return [dataset_unlabeled, dataset_ref, nClusters, "Sonar Dataset"]
    elif id == 13:
        # WDBC
        path = PASTA_SCRIPT / "datasets" / "wdbc.data"
        dataset = pd.read_csv(path, sep=",", header=None)
        dataset_ref = [0 if x == 'M' else 1 for x in dataset.iloc[:, 1].tolist()]

        columns = dataset.columns[[0, 1]]
        dataset_unlabeled = dataset.drop(columns, axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 2

        return [dataset_unlabeled, dataset_ref, nClusters, "Breast Cancer Wisconsin (Diagnostic) Dataset"]
    elif id == 14:
        # Wine
        path = PASTA_SCRIPT / "datasets" / "wine.txt"
        dataset = pd.read_csv(path, sep=",", header=None)
        dataset_ref = dataset.iloc[:, 0].tolist()

        columns = [dataset.columns[0]]

        dataset_unlabeled = dataset.drop(columns, axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 3

        return [dataset_unlabeled, dataset_ref, nClusters, "Wine Dataset"]
    elif id == 15:
        # Zoo
        path = PASTA_SCRIPT / "datasets" / "zoo.data"
        dataset = pd.read_csv(path, sep=",", header=None)
        dataset_ref = [x - 1 for x in dataset.iloc[:, -1].tolist()]

        columns = dataset.columns[[0, -1]]

        dataset_unlabeled = dataset.drop(columns, axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 7

        return [dataset_unlabeled, dataset_ref, nClusters, "Zoo Dataset"]
    elif id == 16:
        # Iris
        path = PASTA_SCRIPT / "datasets" / "iris.txt"
        dataset = pd.read_csv(path, sep=",", header=None)
        dataset_ref = dataset.iloc[:, -1].tolist()

        dataset_unlabeled = dataset.drop(dataset.columns[-1], axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 3

        return [dataset_unlabeled, dataset_ref, nClusters, "Iris Dataset"]
    elif id == 17:
        # Glass
        path = PASTA_SCRIPT / "AlgoritmosClusters" / "datasets" / "glass.txt"
        dataset = pd.read_csv(path, sep=",", header=None)
        dataset_ref = dataset.iloc[:, -1].tolist()

        columns = [dataset.columns[0], dataset.columns[-1]]

        dataset_unlabeled = dataset.drop(columns, axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 6

        return [dataset_unlabeled, dataset_ref, nClusters, "Glass Dataset"]
    elif id == 18:
        # KC2
        dataset = pd.read_csv(PASTA_SCRIPT / "datasets" / "kc2.txt", sep=",", header=None)
        dataset_ref = dataset.iloc[:, -1].tolist()

        dataset_unlabeled = dataset.drop(dataset.columns[-1], axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 2

        return [dataset_unlabeled, dataset_ref, nClusters, "KC2 Dataset"]
    elif id == 19:
        # Balance
        dataset = pd.read_csv(PASTA_SCRIPT / "datasets" / "balance.txt", sep=",", header=None)
        dataset_ref = dataset.iloc[:, 0].tolist()

        columns = [dataset.columns[0]]

        dataset_unlabeled = dataset.drop(columns, axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 3

        return [dataset_unlabeled, dataset_ref, nClusters, "Balance Dataset"]
    elif id == 20:
        # Scene | OPENML: ID 312 | 300 features
        path = PASTA_SCRIPT / "datasets" / "scene.arff"
        data = arff.loadarff(path)

        dataset = pd.DataFrame(data[0])
        dataset[dataset.columns[-1]] = dataset.iloc[:, -1].astype(int)
        dataset = dataset.drop(dataset.columns[294:299], axis=1)

        dataset_ref = dataset.iloc[:, -1].tolist()

        dataset_unlabeled = dataset.drop(dataset.columns[-1], axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 2

        return [dataset_unlabeled, dataset_ref, nClusters, "Scene Dataset"]
    elif id == 21:
        # Madelon | OPENML: ID 1485 | 500 features
        path = PASTA_SCRIPT / "datasets" / "madelon.arff"
        data = arff.loadarff(path)
        dataset = pd.DataFrame(data[0])
        dataset[dataset.columns[-1]] = dataset.iloc[:, -1].astype(int)

        dataset_ref = dataset.iloc[:, -1].tolist()

        dataset_unlabeled = dataset.drop(dataset.columns[-1], axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 2

        return [dataset_unlabeled, dataset_ref, nClusters, "Madelon Dataset"]
    elif id == 22:
        # Hiva Agnostic | OPENML: ID 1039 | 1000 features
        path = PASTA_SCRIPT / "datasets" / "hiva_agnostic.arff"
        data = arff.loadarff(path)
        dataset = pd.DataFrame(data[0])
        dataset[dataset.columns[-1]] = dataset.iloc[:, -1].astype(int)

        dataset_ref = dataset.iloc[:, -1].tolist()

        dataset_unlabeled = dataset.drop(dataset.columns[-1], axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 2

        return [dataset_unlabeled, dataset_ref, nClusters, "Hiva Agnostic Dataset"]

    raise ValueError(f"id {id} nao e um dataset real reconhecido em datasets2")
