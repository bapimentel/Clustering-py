import numpy as np
import pandas as pd
from sklearn.preprocessing import (
    StandardScaler, RobustScaler, PowerTransformer,
    MinMaxScaler, MaxAbsScaler, QuantileTransformer,
)
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold

# Versao de datasets.py restrita aos datasets reais, buscando os dados
# diretamente do repositorio (UCI via ucimlrepo; OpenML via fetch_openml).
#
# Tratamento de variaveis:
#   - continuas: escalonadas e, opcionalmente, reduzidas por PCA (remove a
#     correlacao entre variaveis quantitativas);
#   - categoricas: por padrao, codificadas (one-hot para nominais com mais de
#     dois niveis; 0/1 para binarias) e mantidas fora do PCA; alternativamente,
#     reduzidas por Analise de Correspondencia Multipla (MCA), o analogo do PCA
#     para dados categoricos, que remove a associacao entre categorias.
#   - o espaco final concatena o bloco continuo (com ou sem PCA) e o bloco
#     categorico (one-hot ou coordenadas da MCA).
#
# Requisitos: pip install ucimlrepo prince  (fetch_openml vem com o sklearn).

SEED = 42


# ---------------------------------------------------------------------------
# Registro de datasets: id -> (fonte, chave, nClusters, nome)
# ---------------------------------------------------------------------------

_REGISTRY = {
    4:  ('uci', 'Statlog (Heart)', 2, 'Heart Statlog'),
    6:  ('uci', 'Ionosphere', 2, 'Ionosphere'),
    7:  ('uci', 'Liver Disorders', 2, 'Liver Disorders'),
    9:  ('uci', 'Lymphography', 4, 'Lymphography'),
    10: ('uci', "MONK's Problems", 2, "Monk's Problem"),
    11: ('uci', 'Connectionist Bench (Sonar, Mines vs. Rocks)', 2, 'Sonar'),
    13: ('uci', 'Breast Cancer Wisconsin (Diagnostic)', 2, 'WDBC'),
    14: ('uci', 'Wine', 3, 'Wine'),
    15: ('uci', 'Zoo', 7, 'Zoo'),
    16: ('uci', 'Iris', 3, 'Iris'),
    17: ('uci', 'Glass Identification', 6, 'Glass'),
    19: ('uci', 'Balance Scale', 3, 'Balance Scale'),
    18: ('openml', 1063, 2, 'KC2'),
    20: ('openml', 312, 2, 'Scene'),
    21: ('openml', 1485, 2, 'Madelon'),
    22: ('openml', 1039, 2, 'Hiva Agnostic'),
    101: ('uci', 'Tic-Tac-Toe Endgame', 2, 'Tic-Tac-Toe'),
    102: ('uci', 'Car Evaluation', 4, 'Car Evaluation'),
    103: ('uci', 'Nursery', 5, 'Nursery'),
    104: ('uci', 'Congressional Voting Records', 2, 'Congressional Voting'),
    105: ('uci', 'Hayes-Roth', 3, 'Hayes-Roth'),
    106: ('uci', 'SPECT Heart', 2, 'SPECT Heart'),
    107: ('uci', 'Chess (King-Rook vs. King-Pawn)', 2, 'Chess kr-vs-kp'),
    108: ('uci', 'Soybean (Small)', 4, 'Soybean Small'),
}

REAL_DATASETS = [4, 6, 7, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
MONK_LIKE_DATASETS = [10, 19, 101, 102, 103, 104, 105, 106, 107, 108]


def list_datasets():
    for i in sorted(_REGISTRY):
        source, key, nc, disp = _REGISTRY[i]
        print(f'{i:4d}  {disp:22s}  k={nc}  [{source}:{key}]')


# ---------------------------------------------------------------------------
# Pre-processamento configuravel
#
# prep = None -> "original": so limpo (constantes removidas), continuas sem
#                escalonamento/PCA e categoricas em one-hot.
# prep = {'scaler': s, 'variance': v, 'whiten': w,
#         'cat_reduction': r, 'cat_components': c}
#   Bloco continuo:
#     'scaler'   in {None,'standard','robust','yeojohnson','minmax','maxabs',
#                    'quantile','boxcox'}
#     'variance' in {None, 0.90, 0.95, 0.99, 2}  (None=sem PCA; 2=visualizacao)
#     'whiten'   in {True, False}  (so com PCA)
#   Bloco categorico (independente do bloco continuo):
#     'cat_reduction' in {None, 'mca'}  (None = one-hot; 'mca' = coordenadas MCA)
#     'cat_components' : int (numero de eixos) ou float em (0,1) (fracao de
#                        inercia retida). Padrao 0.95 quando cat_reduction='mca'.
# ---------------------------------------------------------------------------

_SCALERS = {
    'standard': lambda: StandardScaler(),
    'robust': lambda: RobustScaler(quantile_range=(25, 75)),
    'yeojohnson': lambda: PowerTransformer(method='yeo-johnson', standardize=True),
    'minmax': lambda: MinMaxScaler(),
    'maxabs': lambda: MaxAbsScaler(),
    'quantile': lambda: QuantileTransformer(output_distribution='normal',
                                            random_state=SEED),
    'boxcox': lambda: PowerTransformer(method='box-cox', standardize=True),
}


def _scale_non_binary(X, kind):
    scaler = _SCALERS[kind]()
    if hasattr(scaler, 'n_quantiles'):
        scaler.set_params(n_quantiles=min(scaler.n_quantiles, X.shape[0]))
    is_binary = np.array([len(np.unique(X[:, j])) <= 2 for j in range(X.shape[1])])
    if is_binary.all():
        return X
    Xc = X.copy()
    Xc[:, ~is_binary] = scaler.fit_transform(X[:, ~is_binary])
    return Xc


def _one_hot(cat_df):
    # Binaria -> 1 coluna 0/1; nominal (>2 niveis) -> one-hot. Remove constantes.
    if cat_df is None or cat_df.shape[1] == 0:
        return np.empty((0 if cat_df is None else len(cat_df), 0))
    pieces = []
    for c in cat_df.columns:
        s = cat_df[c].astype('string')
        if s.nunique(dropna=True) <= 2:
            pieces.append(pd.factorize(s)[0].astype(float).reshape(-1, 1))
        else:
            d = pd.get_dummies(s, prefix=str(c), dummy_na=False).astype(float)
            pieces.append(d.to_numpy())
    M = np.hstack(pieces) if pieces else np.empty((len(cat_df), 0))
    if M.shape[1] > 0:
        M = VarianceThreshold(0.0).fit_transform(M)
    return M


def _mca_transform(cat_df, keep=0.95):
    # Reduz o bloco categorico por Analise de Correspondencia Multipla.
    import prince
    df = cat_df.astype('string').fillna('__nan__')
    # Descarta colunas constantes (uma unica categoria), que nao geram eixos.
    df = df.loc[:, [c for c in df.columns if df[c].nunique() > 1]]
    if df.shape[1] == 0:
        return np.empty((len(cat_df), 0))

    # Tabela indicadora (disjuntiva) em ponto flutuante. Passar a indicadora
    # pronta com one_hot=False evita o dtype booleano que o prince gera
    # internamente e que quebra a multiplicacao esparsa.
    ind = pd.get_dummies(df, columns=list(df.columns)).astype(float)
    n_vars = df.shape[1]
    max_comp = min(max(ind.shape[1] - n_vars, 1), 100)

    mca = prince.MCA(n_components=max_comp, random_state=SEED, one_hot=False)
    coords = mca.fit_transform(ind).to_numpy()

    if isinstance(keep, float) and 0.0 < keep < 1.0:
        pov = np.asarray(mca.percentage_of_variance_, dtype=float)  # em %
        cum = np.cumsum(pov)
        k = int(np.searchsorted(cum, keep * 100.0) + 1)
    elif isinstance(keep, (int, np.integer)) and keep >= 1:
        k = int(keep)
    else:
        k = coords.shape[1]
    k = min(max(k, 1), coords.shape[1])
    return coords[:, :k]


def _build_categorical(cat_df, prep):
    if cat_df is None or cat_df.shape[1] == 0:
        n = 0 if cat_df is None else len(cat_df)
        return np.empty((n, 0))
    if prep is not None and prep.get('cat_reduction') == 'mca':
        return _mca_transform(cat_df, prep.get('cat_components', 0.95))
    return _one_hot(cat_df)


def _apply_prep(cont, cat_df, prep):
    cont = np.asarray(cont, dtype=float)

    # Etapa fixa: remocao de variaveis continuas constantes.
    if cont.shape[1] > 0:
        cont = VarianceThreshold(0.0).fit_transform(cont)

    # Bloco categorico (independe do escalonamento/PCA das continuas).
    cat_block = _build_categorical(cat_df, prep)

    if prep is not None and cont.shape[1] > 0:
        scaler = prep.get('scaler')
        if scaler is not None:
            cont = _scale_non_binary(cont, scaler)

        variance = prep.get('variance')
        whiten = prep.get('whiten', False)
        if variance is not None:
            n_components = 2 if variance == 2 else variance
            cont = PCA(n_components=n_components, whiten=whiten,
                       random_state=SEED).fit_transform(cont)

    blocks = [b for b in (cont, cat_block) if b.shape[1] > 0]
    if not blocks:
        return cont  # nada apos limpeza
    return np.hstack(blocks)


def selectDataset(id, prep=None):
    cont, cat_df, ref, nClusters, name = _load(id)
    X = _apply_prep(cont, cat_df, prep)
    return [X, ref, nClusters, name]


# ---------------------------------------------------------------------------
# Carregamento a partir do repositorio, com cache em memoria.
# ---------------------------------------------------------------------------

_RAW_CACHE = {}


def _encode_frame(features, targets, cat_names):
    # Separa o bloco continuo (matriz numerica) do bloco categorico (DataFrame
    # de categorias em texto). Remove linhas com ausencia nas continuas.
    if isinstance(targets, pd.Series):
        targets = targets.to_frame()

    X = features.copy()
    cont_cols = [c for c in X.columns if c not in cat_names]
    cat_cols = [c for c in X.columns if c in cat_names]

    if cont_cols:
        cont_full = X[cont_cols].apply(pd.to_numeric, errors='coerce')
        keep = cont_full.notna().all(axis=1).to_numpy()
    else:
        keep = np.ones(len(X), dtype=bool)

    X = X.loc[keep].reset_index(drop=True)
    targets = targets.loc[keep].reset_index(drop=True)

    if cont_cols:
        cont = X[cont_cols].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    else:
        cont = np.empty((len(X), 0))

    if cat_cols:
        cat_df = X[cat_cols].astype('string').reset_index(drop=True)
    else:
        cat_df = pd.DataFrame(index=range(len(X)))

    ref = pd.factorize(targets.iloc[:, 0])[0].tolist()
    return cont, cat_df, ref


def _uci_categorical_names(ds, feature_columns):
    cat = set()
    try:
        v = ds.variables
        for _, row in v.iterrows():
            name = row.get('name')
            role = str(row.get('role', '')).strip().lower()
            vtype = str(row.get('type', '')).strip().lower()
            if name in feature_columns and role == 'feature' and vtype == 'categorical':
                cat.add(name)
    except Exception:
        pass
    return cat


def _from_uci(name):
    from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(name=name)
    feats = ds.data.features
    cat_names = _uci_categorical_names(ds, set(feats.columns))
    for c in feats.columns:
        if feats[c].dtype == object or str(feats[c].dtype) == 'category':
            cat_names.add(c)
    return _encode_frame(feats, ds.data.targets, cat_names)


def _from_openml(data_id):
    from sklearn.datasets import fetch_openml
    ds = fetch_openml(data_id=data_id, as_frame=True)
    feats = ds.data
    cat_names = {c for c in feats.columns
                 if str(feats[c].dtype) in ('category', 'object')}
    return _encode_frame(feats, ds.target, cat_names)


def _load(id):
    if id not in _REGISTRY:
        raise ValueError(f'id {id} nao esta no registro de datasets2')

    if id not in _RAW_CACHE:
        source, key, nClusters, display = _REGISTRY[id]
        if source == 'uci':
            cont, cat_df, ref = _from_uci(key)
        elif source == 'openml':
            cont, cat_df, ref = _from_openml(key)
        else:
            raise ValueError(f'fonte desconhecida: {source}')
        _RAW_CACHE[id] = [cont, cat_df, list(ref), nClusters, display]

    cont, cat_df, ref, nClusters, display = _RAW_CACHE[id]
    return [cont.copy(), cat_df.copy(), list(ref), nClusters, display]