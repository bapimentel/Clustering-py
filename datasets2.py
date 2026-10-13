import pickle
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import (
    StandardScaler, RobustScaler, PowerTransformer,
    MinMaxScaler, MaxAbsScaler, QuantileTransformer,
)
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold

# Versao de datasets.py restrita a 50 datasets reais de classificacao,
# todos buscados diretamente do repositorio UCI via ucimlrepo.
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
# Requisitos: pip install ucimlrepo prince

SEED = 42

# Pasta persistente para os datasets. Ela fica ao lado deste arquivo .py,
# permitindo que os experimentos sejam executados sem internet depois do
# primeiro download.
DATASETS_DIR = Path(__file__).resolve().parent / 'datasets'
_CACHE_VERSION = 1


# ---------------------------------------------------------------------------
# Registro de datasets: id -> (fonte, chave, nClusters, nome)
# ---------------------------------------------------------------------------

_REGISTRY = {
    1:  ('uci', 'Statlog (Heart)', 2, 'Heart Statlog'),
    2:  ('uci', 'Ionosphere', 2, 'Ionosphere'),
    3:  ('uci', 'Liver Disorders', 2, 'Liver Disorders'),
    4:  ('uci', 'Lymphography', 4, 'Lymphography'),
    5:  ('uci', "MONK's Problems", 2, "Monk's Problem"),
    6:  ('uci', 'Connectionist Bench (Sonar, Mines vs. Rocks)', 2, 'Sonar'),
    7:  ('uci', 'Breast Cancer Wisconsin (Diagnostic)', 2, 'WDBC'),
    8:  ('uci', 'Wine', 3, 'Wine'),
    9:  ('uci', 'Zoo', 7, 'Zoo'),
    10: ('uci', 'Iris', 3, 'Iris'),
    11: ('uci', 'Glass Identification', 6, 'Glass'),
    12: ('uci', 'Balance Scale', 3, 'Balance Scale'),
    13: ('uci', 'Primary Tumor', 22, 'Primary Tumor'),
    14: ('uci', 'Maternal Health Risk', 3, 'Maternal Health Risk'),
    15: ('uci', 'Thoracic Surgery Data', 2, 'Thoracic Surgery'),
    16: ('uci', 'Tic-Tac-Toe Endgame', 2, 'Tic-Tac-Toe'),
    17: ('uci', 'Car Evaluation', 4, 'Car Evaluation'),
    18: ('uci', 'Nursery', 5, 'Nursery'),
    19: ('uci', 'Congressional Voting Records', 2, 'Congressional Voting'),
    20: ('uci', 'Hayes-Roth', 3, 'Hayes-Roth'),
    21: ('uci', 'SPECT Heart', 2, 'SPECT Heart'),
    22: ('uci', 'Chess (King-Rook vs. King-Pawn)', 2, 'Chess kr-vs-kp'),
    23: ('uci', 'Soybean (Small)', 4, 'Soybean Small'),

    24: ('uci', 'Adult', 2, 'Adult'),
    25: ('uci', 'Breast Cancer Wisconsin (Original)', 2, 'Breast Cancer Wisconsin Original'),
    26: ('uci', 'Credit Approval', 2, 'Credit Approval'),
    27: ('uci', 'Dermatology', 6, 'Dermatology'),
    28: ('uci', 'Ecoli', 8, 'Ecoli'),
    29: ('uci', "Haberman's Survival", 2, 'Haberman Survival'),
    30: ('uci', 'Hepatitis', 2, 'Hepatitis'),
    31: ('uci', 'Mushroom', 2, 'Mushroom'),
    32: ('uci', 'Page Blocks Classification', 5, 'Page Blocks'),
    33: ('uci', 'Optical Recognition of Handwritten Digits', 10, 'Optical Digits'),
    34: ('uci', 'Pen-Based Recognition of Handwritten Digits', 10, 'Pen Digits'),
    35: ('uci', 'Spambase', 2, 'Spambase'),
    36: ('uci', 'Statlog (German Credit Data)', 2, 'German Credit'),
    37: ('uci', 'Statlog (Landsat Satellite)', 6, 'Landsat Satellite'),
    38: ('uci', 'Statlog (Vehicle Silhouettes)', 4, 'Vehicle Silhouettes'),
    39: ('uci', 'MAGIC Gamma Telescope', 2, 'MAGIC Gamma'),
    40: ('uci', 'Mammographic Mass', 2, 'Mammographic Mass'),
    41: ('uci', 'Parkinsons', 2, 'Parkinsons'),
    42: ('uci', 'Blood Transfusion Service Center', 2, 'Blood Transfusion'),
    43: ('uci', 'Vertebral Column', 3, 'Vertebral Column'),
    44: ('uci', 'Banknote Authentication', 2, 'Banknote Authentication'),
    45: ('uci', 'Phishing Websites', 2, 'Phishing Websites'),
    46: ('uci', 'Chronic Kidney Disease', 2, 'Chronic Kidney Disease'),
    47: ('uci', 'Dry Bean', 7, 'Dry Bean'),
    48: ('uci', 'Image Segmentation', 7, 'Image Segmentation'),
    49: ('uci', 'Contraceptive Method Choice', 3, 'Contraceptive Method Choice'),
}


# Todos os 50 datasets registrados sao bases reais.
REAL_DATASETS = list(range(1, 51))

# Mantem o mesmo grupo especial que existia no arquivo original, com os IDs
# atualizados apos a renumeracao.
MONK_LIKE_DATASETS = [5, 12, 17, 18, 19, 20, 21, 22, 23, 24]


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


def _remove_constant_columns(X):
    """Remove colunas de variancia zero sem falhar se TODAS forem constantes."""
    X = np.asarray(X, dtype=float)

    if X.ndim != 2:
        raise ValueError('X deve ser uma matriz 2D')

    if X.shape[1] == 0:
        return X

    variances = np.var(X, axis=0)
    keep = np.isfinite(variances) & (variances > 0.0)
    return X[:, keep]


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
    return _remove_constant_columns(M)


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


def _pca_reduce(Z, variance, whiten):
    # Reducao por PCA robusta e independente de dataset.
    #
    # Se ``variance`` for inteiro (por exemplo, 2 ou 5), ele representa o
    # numero desejado de componentes. Quando o dataset possui menos variaveis
    # que o solicitado, usa automaticamente todas as variaveis disponiveis:
    #
    #     n_components = min(componentes_solicitados, numero_de_variaveis)
    #
    # Exemplo: PCA=5 em um dataset com 4 variaveis -> PCA com 4 componentes.
    #
    # Se ``variance`` for float em (0, 1), continua representando a fracao de
    # variancia explicada que deve ser preservada.
    #
    # O branqueamento e feito de forma estavel: cada componente e dividido pelo
    # seu desvio-padrao empirico, e componentes degenerados (variancia ~ 0) sao
    # descartados, evitando divisao por zero e infinitos.
    Z = np.asarray(Z, dtype=float)
    n, p = Z.shape
    if p == 0 or n < 2:
        return Z

    if isinstance(variance, (int, np.integer)) and not isinstance(variance, bool):
        if variance < 1:
            raise ValueError('O numero de componentes do PCA deve ser >= 1')
        n_components = min(int(variance), p)
    else:
        n_components = variance  # fracao em (0, 1)

    Y = PCA(n_components=n_components, whiten=False,
            random_state=SEED).fit_transform(Z)

    if whiten:
        std = Y.std(axis=0, ddof=0)
        keep = np.isfinite(std) & (std > 1e-9)
        if keep.any():
            Y = Y[:, keep] / std[keep]
        else:
            Y = np.empty((Y.shape[0], 0))
    return Y


def _apply_prep(cont, cat_df, prep):
    cont = np.asarray(cont, dtype=float)

    # Etapa fixa: remocao de variaveis continuas constantes.
    # A funcao auxiliar nao falha se todas as colunas forem constantes.
    cont = _remove_constant_columns(cont)

    # Bloco categorico (independe do escalonamento/PCA das continuas).
    cat_block = _build_categorical(cat_df, prep)

    variance = None
    whiten = False
    if prep is not None:
        whiten = prep.get('whiten', False)
        variance = prep.get('variance')

        if cont.shape[1] > 0 and prep.get('scaler') is not None:
            cont = _scale_non_binary(cont, prep['scaler'])

        # Fracao de variancia: PCA remove a correlacao apenas do bloco continuo;
        # as categoricas ficam de fora. Para numeros inteiros, _pca_reduce limita
        # automaticamente o numero de componentes ao numero de variaveis disponiveis.
        # (variance == 2 continua tratado adiante sobre o espaco completo.)
        if variance is not None and variance != 2 and cont.shape[1] > 0:
            cont = _pca_reduce(cont, variance, whiten)

    # Monta o espaco final (continuo + categorico).
    blocks = [b for b in (cont, cat_block) if b.shape[1] > 0]
    if not blocks:
        return cont  # nada apos limpeza
    Z = np.hstack(blocks)

    # variance == 2: projeta o espaco COMPLETO em 2 dimensoes, sejam as
    # variaveis continuas ou categoricas. Vale para qualquer dataset e nunca
    # falha por falta de colunas, pois o numero de componentes e limitado.
    if variance == 2 and Z.shape[1] > 0:
        Z = _remove_constant_columns(Z)
        Z = _pca_reduce(Z, 2, whiten)

    return Z


def selectDataset(id, prep=None):
    cont, cat_df, ref, nClusters, name = _load(id)
    X = _apply_prep(cont, cat_df, prep)
    return [X, ref, nClusters, name]


# ---------------------------------------------------------------------------
# selectDataset usa a UCI online na primeira solicitacao de cada dataset.
# Em chamadas seguintes, usa apenas o cache em memoria deste processo.
# Os arquivos locais na pasta datasets nao sao lidos nem modificados.
# As funcoes legadas de cache em disco continuam disponiveis para uso futuro.
# ---------------------------------------------------------------------------

_RAW_CACHE = {}


class _CompatibleStringDtype(pd.StringDtype):
    def __init__(self, *args, **kwargs):
        storage = args[0] if args else kwargs.get('storage', None)
        try:
            super().__init__(storage=storage)
        except (TypeError, ValueError):
            super().__init__(storage='python')


class _CompatibleCacheUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == 'StringDtype' and module.startswith('pandas.'):
            return _CompatibleStringDtype
        return super().find_class(module, name)


def _load_legacy_pickle(f):
    """Lida com pandas antigos que nao aceitam StringDtype(storage, na_value)."""
    original_init = pd.StringDtype.__init__

    def compatible_init(self, *args, **kwargs):
        storage = args[0] if args else kwargs.pop('storage', None)
        kwargs.pop('na_value', None)
        try:
            original_init(self, storage=storage)
        except (TypeError, ValueError):
            original_init(self, storage='python')

    # Tambem cobre reconstrutores internos do pandas que instanciam
    # pd.StringDtype diretamente, sem passar por find_class do Unpickler.
    try:
        pd.StringDtype.__init__ = compatible_init
        return _CompatibleCacheUnpickler(f).load()
    finally:
        pd.StringDtype.__init__ = original_init


def _dataset_cache_path(id):
    """Caminho do arquivo local correspondente ao dataset ``id``."""
    return DATASETS_DIR / ('dataset_%02d.pkl' % id)


def _save_dataset_to_disk(id, cont, cat_df, ref, nClusters, display):
    """Salva a representacao bruta usada pelos experimentos em disco."""
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)

    source, key, _, _ = _REGISTRY[id]
    payload = {
        'cache_version': _CACHE_VERSION,
        'dataset_id': id,
        'source': source,
        'key': key,
        'cont': np.asarray(cont, dtype=float),
        'cat_df': cat_df.astype(object),
        'ref': list(ref),
        'nClusters': nClusters,
        'display': display,
    }

    path = _dataset_cache_path(id)
    tmp_path = path.with_suffix('.tmp')
    with tmp_path.open('wb') as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Troca atomica: evita deixar um .pkl incompleto se a gravacao falhar.
    tmp_path.replace(path)
    return path


def _load_dataset_from_disk(id):
    """Le e valida um dataset previamente salvo em ./datasets."""
    path = _dataset_cache_path(id)
    with path.open('rb') as f:
        try:
            payload = pickle.load(f)
        except TypeError as error:
            if 'StringDtype.__init__()' not in str(error):
                raise
            f.seek(0)
            payload = _load_legacy_pickle(f)

    source, key, nClusters, display = _REGISTRY[id]

    if payload.get('cache_version') != _CACHE_VERSION:
        raise ValueError('versao de cache incompativel')
    if payload.get('dataset_id') != id:
        raise ValueError('arquivo de cache pertence a outro dataset')
    if payload.get('source') != source or payload.get('key') != key:
        raise ValueError('registro local nao corresponde ao registro atual')

    cont = np.asarray(payload['cont'], dtype=float)
    cat_df = payload['cat_df'].astype(object)
    ref = list(payload['ref'])

    # nClusters/display vem do registro atual para evitar novo download quando
    # houver apenas alteracao de metadados locais.
    return [cont, cat_df, ref, nClusters, display]


def download_dataset(id, force=False):
    """Garante que o dataset ``id`` esteja salvo localmente em ./datasets."""
    if id not in _REGISTRY:
        raise ValueError('id %s nao esta no registro de datasets2' % id)

    path = _dataset_cache_path(id)

    if path.exists() and not force:
        try:
            cont, cat_df, ref, nClusters, display = _load_dataset_from_disk(id)
            _RAW_CACHE[id] = [cont, cat_df, list(ref), nClusters, display]
            return path
        except Exception as error:
            raise RuntimeError(
                'Nao foi possivel ler %s sem internet: %s: %s. '
                'O arquivo local foi preservado.'
                % (path, type(error).__name__, error)
            ) from error

    source, key, nClusters, display = _REGISTRY[id]
    if source != 'uci':
        raise ValueError(
            'fonte desconhecida: %s. Este arquivo usa apenas UCI.' % source
        )

    try:
        cont, cat_df, ref = _from_uci(key)
    except Exception as error:
        raise RuntimeError(
            'Nao foi possivel obter o dataset %d (%s) da UCI. '
            'Se voce estiver sem internet, execute download_all_datasets() '
            'quando houver conexao e mantenha a pasta %s junto deste arquivo. '
            'Erro original: %s: %s'
            % (id, display, DATASETS_DIR, type(error).__name__, error)
        )

    _save_dataset_to_disk(id, cont, cat_df, ref, nClusters, display)
    _RAW_CACHE[id] = [cont, cat_df, list(ref), nClusters, display]
    return path


def download_all_datasets(force=False):
    """
    Baixa e salva localmente todos os datasets registrados (IDs 1 a 50).

    Se algum download falhar, a funcao continua com os demais e retorna um
    resumo. Depois que todos estiverem salvos, os experimentos rodam offline.
    """
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)

    available = []
    failed = {}
    total = len(_REGISTRY)

    for position, id in enumerate(sorted(_REGISTRY), start=1):
        display = _REGISTRY[id][3]
        path = _dataset_cache_path(id)
        already_local = path.exists() and not force

        try:
            download_dataset(id, force=force)
            available.append(id)
            status = 'local' if already_local else 'salvo'
            print(
                '[%02d/%02d] ID %02d - %s: %s'
                % (position, total, id, display, status)
            )
        except Exception as error:
            failed[id] = str(error)
            print(
                '[%02d/%02d] ID %02d - %s: FALHOU - %s'
                % (position, total, id, display, error)
            )

    print('\nDatasets disponiveis localmente: %d/%d' % (len(available), total))
    if failed:
        print('Falhas: %s' % sorted(failed))
    else:
        print('Todos os datasets estao prontos para uso offline.')

    return {'available': available, 'failed': failed}


def repair_local_cache():
    """Regrava caches antigos em formato compativel, sem acessar a internet."""
    repaired = []
    failed = {}
    missing = []

    for id in sorted(_REGISTRY):
        path = _dataset_cache_path(id)
        if not path.exists():
            missing.append(id)
            continue
        try:
            cont, cat_df, ref, nClusters, display = _load_dataset_from_disk(id)
            backup = path.with_suffix('.pkl.bak')
            if not backup.exists():
                shutil.copy2(path, backup)
            _save_dataset_to_disk(id, cont, cat_df, ref, nClusters, display)
            _RAW_CACHE[id] = [cont, cat_df, list(ref), nClusters, display]
            repaired.append(id)
            print('Dataset %02d: cache recuperado' % id)
        except Exception as error:
            failed[id] = '%s: %s' % (type(error).__name__, error)
            print('Dataset %02d: erro de leitura (%s)' % (id, failed[id]))

    print('Recuperados: %d | Ausentes: %d | Falhas: %d' % (
        len(repaired), len(missing), len(failed)
    ))
    return {'repaired': repaired, 'missing': missing, 'failed': failed}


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
        variables = ds.variables
        for _, row in variables.iterrows():
            name = str(row.get('name'))
            role = str(row.get('role', '')).strip().lower()
            variable_type = str(row.get('type', '')).strip().lower()

            if (
                name in feature_columns
                and role == 'feature'
                and variable_type == 'categorical'
            ):
                cat.add(name)
    except Exception as error:
        print(
            '[AVISO] Nao foi possivel consultar os metadados de tipos da UCI: '
            f'{type(error).__name__}: {error}'
        )

    return cat


def _make_columns_unique(df):
    """Retorna uma copia do DataFrame com nomes de colunas unicos.

    Exemplo:
        feature, feature, feature
    torna-se:
        feature, feature__dup1, feature__dup2
    """
    df = df.copy()

    occurrences = {}
    unique_columns = []

    for column in df.columns:
        original_name = str(column)
        occurrence = occurrences.get(original_name, 0)

        if occurrence == 0:
            unique_name = original_name
        else:
            unique_name = f'{original_name}__dup{occurrence}'

        unique_columns.append(unique_name)
        occurrences[original_name] = occurrence + 1

    df.columns = unique_columns
    return df


def _is_categorical_dtype(dtype):
    """Identifica tipos que devem ser tratados como categoricos."""
    return (
        pd.api.types.is_object_dtype(dtype)
        or pd.api.types.is_string_dtype(dtype)
        or isinstance(dtype, pd.CategoricalDtype)
        or str(dtype) == 'category'
    )


def _from_uci(name):
    from ucimlrepo import fetch_ucirepo

    ds = fetch_ucirepo(name=name)
    feats = ds.data.features.copy()
    targets = ds.data.targets

    if not isinstance(feats, pd.DataFrame):
        feats = pd.DataFrame(feats)

    original_columns = [str(column) for column in feats.columns]

    declared_categorical = _uci_categorical_names(
        ds,
        set(original_columns),
    )

    duplicated_columns = pd.Index(original_columns)[
        pd.Index(original_columns).duplicated(keep=False)
    ].tolist()

    if duplicated_columns:
        print(
            f'[UCI:{name}] Colunas duplicadas encontradas: '
            f'{duplicated_columns}. Os nomes serao ajustados.'
        )

    # Depois desta etapa, selecionar feats[coluna] sempre retorna uma Series.
    feats = _make_columns_unique(feats)

    cat_names = set()

    # Preserva a classificacao fornecida pelos metadados da UCI mesmo depois
    # de renomear as ocorrencias duplicadas.
    for original_name, unique_name in zip(original_columns, feats.columns):
        if original_name in declared_categorical:
            cat_names.add(unique_name)

    # A verificacao por posicao evita o erro em que feats[c] retorna um
    # DataFrame quando havia mais de uma coluna com o mesmo nome.
    for position, column_name in enumerate(feats.columns):
        column = feats.iloc[:, position]
        if _is_categorical_dtype(column.dtype):
            cat_names.add(column_name)

    return _encode_frame(feats, targets, cat_names)



def _load(id):
    """Busca na UCI; se falhar e houver cache local em disco, usa o cache.

    Prioridade: cache em memoria (processo atual) > UCI online > cache local
    em disco (datasets/dataset_XX.pkl), usado apenas como contingencia para
    erros transitorios de rede/servidor da UCI.
    """
    if id not in _REGISTRY:
        raise ValueError('id %s nao esta no registro de datasets2' % id)

    if id not in _RAW_CACHE:
        source, key, nClusters, display = _REGISTRY[id]
        if source != 'uci':
            raise ValueError('fonte desconhecida: %s' % source)
        print('[UCI] Obtendo dataset %02d - %s pela internet...' % (id, display))
        try:
            cont, cat_df, ref = _from_uci(key)
        except ModuleNotFoundError as error:
            if error.name == 'ucimlrepo':
                raise RuntimeError(
                    'Instale o pacote para baixar datasets da UCI: '
                    'python -m pip install ucimlrepo'
                ) from error
            raise
        except Exception as error:
            cache_path = _dataset_cache_path(id)
            if cache_path.exists():
                print(
                    '[AVISO] Falha ao baixar dataset %02d da UCI (%s: %s). '
                    'Usando cache local em %s.'
                    % (id, type(error).__name__, error, cache_path)
                )
                cont, cat_df, ref, nClusters, display = _load_dataset_from_disk(id)
            else:
                raise RuntimeError(
                    'Falha no download do dataset %d (%s) da UCI: %s: %s'
                    % (id, display, type(error).__name__, error)
                ) from error
        _RAW_CACHE[id] = [cont, cat_df, list(ref), nClusters, display]

    cont, cat_df, ref, nClusters, display = _RAW_CACHE[id]
    return [cont.copy(), cat_df.copy(), list(ref), nClusters, display]
