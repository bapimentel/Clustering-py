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

# Real classification datasets for the real-data experiments, all fetched from
# the UCI repository with ucimlrepo (49 datasets, see _REGISTRY).
#
# Treatment of the variables:
#   - continuous: scaled and, optionally, reduced by PCA (which removes the
#     correlation between the quantitative variables);
#   - categorical: by default, encoded (one-hot for nominal variables with more
#     than two levels; 0/1 for binary ones) and kept out of the PCA; alternatively,
#     reduced by Multiple Correspondence Analysis (MCA), the analogue of PCA for
#     categorical data, which removes the association between categories.
#   - the final space concatenates the continuous block (with or without PCA) and
#     the categorical block (one-hot or MCA coordinates).
#
# Requirements: pip install ucimlrepo prince

SEED = 42

# Persistent folder for the datasets. It sits next to this .py file, so the
# experiments can run without internet after the first download.
DATASETS_DIR = Path(__file__).resolve().parent / 'datasets'
_CACHE_VERSION = 1


# ---------------------------------------------------------------------------
# Dataset registry: id -> (source, key, nClusters, name)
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


# Every registered dataset is a real dataset.
REAL_DATASETS = sorted(_REGISTRY)

# Keeps the special group of the original file, with the ids updated after
# the renumbering.
MONK_LIKE_DATASETS = [5, 12, 17, 18, 19, 20, 21, 22, 23, 24]


def list_datasets():
    for i in sorted(_REGISTRY):
        source, key, nc, disp = _REGISTRY[i]
        print(f'{i:4d}  {disp:22s}  k={nc}  [{source}:{key}]')


# ---------------------------------------------------------------------------
# Configurable preprocessing
#
# prep = None -> "original": only cleaned (constant columns removed), continuous
#                variables without scaling/PCA and categorical ones as one-hot.
# prep = {'scaler': s, 'variance': v, 'whiten': w,
#         'cat_reduction': r, 'cat_components': c}
#   Continuous block:
#     'scaler'   in {None,'standard','robust','yeojohnson','minmax','maxabs',
#                    'quantile','boxcox'}
#     'variance' in {None, 0.90, 0.95, 0.99, 2, 5, ...}
#                None = no PCA; a float in (0, 1) = fraction of variance kept;
#                an integer = number of components (2 = 2-D projection of the
#                whole space, for visualization)
#     'whiten'   in {True, False}  (only with PCA)
#   Categorical block (independent of the continuous block):
#     'cat_reduction' in {None, 'mca'}  (None = one-hot; 'mca' = MCA coordinates)
#     'cat_components' : int (number of axes) or float in (0,1) (fraction of
#                        inertia kept). Default 0.95 when cat_reduction='mca'.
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
    """Remove zero-variance columns, without failing when ALL of them are constant."""
    X = np.asarray(X, dtype=float)

    if X.ndim != 2:
        raise ValueError('X must be a 2-D matrix')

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
    # Binary -> one 0/1 column; nominal (>2 levels) -> one-hot. Removes constant columns.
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
    # Reduces the categorical block by Multiple Correspondence Analysis.
    import prince
    df = cat_df.astype('string').fillna('__nan__')
    # Drop constant columns (a single category), which produce no axes.
    df = df.loc[:, [c for c in df.columns if df[c].nunique() > 1]]
    if df.shape[1] == 0:
        return np.empty((len(cat_df), 0))

    # Floating-point indicator (disjunctive) table. Passing the ready-made
    # indicator with one_hot=False avoids the boolean dtype that prince builds
    # internally, which breaks the sparse multiplication.
    ind = pd.get_dummies(df, columns=list(df.columns)).astype(float)
    n_vars = df.shape[1]
    max_comp = min(max(ind.shape[1] - n_vars, 1), 100)

    mca = prince.MCA(n_components=max_comp, random_state=SEED, one_hot=False)
    coords = mca.fit_transform(ind).to_numpy()

    if isinstance(keep, float) and 0.0 < keep < 1.0:
        pov = np.asarray(mca.percentage_of_variance_, dtype=float)  # in %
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
    # PCA reduction that works for any dataset.
    #
    # If ``variance`` is an integer (for example, 2 or 5), it is the desired
    # number of components. When the dataset has fewer variables than that,
    # all the available variables are used:
    #
    #     n_components = min(requested_components, number_of_variables)
    #
    # Example: PCA=5 on a dataset with 4 variables -> PCA with 4 components.
    #
    # If ``variance`` is a float in (0, 1), it is the fraction of explained
    # variance to keep.
    #
    # Whitening is done in a stable way: each component is divided by its
    # empirical standard deviation, and degenerate components (variance ~ 0) are
    # dropped, which avoids divisions by zero and infinite values.
    Z = np.asarray(Z, dtype=float)
    n, p = Z.shape
    if p == 0 or n < 2:
        return Z

    if isinstance(variance, (int, np.integer)) and not isinstance(variance, bool):
        if variance < 1:
            raise ValueError('The number of PCA components must be >= 1')
        n_components = min(int(variance), p)
    else:
        n_components = variance  # fraction in (0, 1)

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

    # Fixed step: remove constant continuous variables.
    # The helper does not fail when every column is constant.
    cont = _remove_constant_columns(cont)

    # Categorical block (independent of the scaling/PCA of the continuous block).
    cat_block = _build_categorical(cat_df, prep)

    variance = None
    whiten = False
    if prep is not None:
        whiten = prep.get('whiten', False)
        variance = prep.get('variance')

        if cont.shape[1] > 0 and prep.get('scaler') is not None:
            cont = _scale_non_binary(cont, prep['scaler'])

        # Variance fraction: the PCA removes the correlation of the continuous
        # block only; the categorical variables stay out. For integers,
        # _pca_reduce caps the number of components at the number of variables.
        # (variance == 2 is handled below, on the whole space.)
        if variance is not None and variance != 2 and cont.shape[1] > 0:
            cont = _pca_reduce(cont, variance, whiten)

    # Build the final space (continuous + categorical).
    blocks = [b for b in (cont, cat_block) if b.shape[1] > 0]
    if not blocks:
        return cont  # nothing left after cleaning
    Z = np.hstack(blocks)

    # variance == 2: projects the WHOLE space onto 2 dimensions, whether the
    # variables are continuous or categorical. Works for any dataset and never
    # fails for lack of columns, because the number of components is capped.
    if variance == 2 and Z.shape[1] > 0:
        Z = _remove_constant_columns(Z)
        Z = _pca_reduce(Z, 2, whiten)

    return Z


def selectDataset(id, prep=None):
    cont, cat_df, ref, nClusters, name = _load(id)
    X = _apply_prep(cont, cat_df, prep)
    return [X, ref, nClusters, name]


# ---------------------------------------------------------------------------
# selectDataset fetches each dataset from UCI (online) the first time it is
# requested; later calls use the in-memory cache of this process. The local
# files in the datasets folder are only read when the download fails, and they
# are never modified. The disk-cache functions below are kept for later use.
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
    """Handles old pandas versions that do not accept StringDtype(storage, na_value)."""
    original_init = pd.StringDtype.__init__

    def compatible_init(self, *args, **kwargs):
        storage = args[0] if args else kwargs.pop('storage', None)
        kwargs.pop('na_value', None)
        try:
            original_init(self, storage=storage)
        except (TypeError, ValueError):
            original_init(self, storage='python')

    # Also covers internal pandas reconstructors that build pd.StringDtype
    # directly, without going through the Unpickler's find_class.
    try:
        pd.StringDtype.__init__ = compatible_init
        return _CompatibleCacheUnpickler(f).load()
    finally:
        pd.StringDtype.__init__ = original_init


def _dataset_cache_path(id):
    """Path of the local file of dataset ``id``."""
    return DATASETS_DIR / ('dataset_%02d.pkl' % id)


def _save_dataset_to_disk(id, cont, cat_df, ref, nClusters, display):
    """Save the raw representation used by the experiments to disk."""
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

    # Atomic swap: never leaves an incomplete .pkl behind if writing fails.
    tmp_path.replace(path)
    return path


def _load_dataset_from_disk(id):
    """Read and check a dataset previously saved in ./datasets."""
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
        raise ValueError('incompatible cache version')
    if payload.get('dataset_id') != id:
        raise ValueError('the cache file belongs to another dataset')
    if payload.get('source') != source or payload.get('key') != key:
        raise ValueError('the local record does not match the current registry')

    cont = np.asarray(payload['cont'], dtype=float)
    cat_df = payload['cat_df'].astype(object)
    ref = list(payload['ref'])

    # nClusters/display come from the current registry, so a change in the local
    # metadata alone does not require a new download.
    return [cont, cat_df, ref, nClusters, display]


def download_dataset(id, force=False):
    """Make sure dataset ``id`` is saved locally in ./datasets."""
    if id not in _REGISTRY:
        raise ValueError('id %s is not in the dataset registry of datasets_real' % id)

    path = _dataset_cache_path(id)

    if path.exists() and not force:
        try:
            cont, cat_df, ref, nClusters, display = _load_dataset_from_disk(id)
            _RAW_CACHE[id] = [cont, cat_df, list(ref), nClusters, display]
            return path
        except Exception as error:
            raise RuntimeError(
                'Could not read %s without internet: %s: %s. '
                'The local file was kept.'
                % (path, type(error).__name__, error)
            ) from error

    source, key, nClusters, display = _REGISTRY[id]
    if source != 'uci':
        raise ValueError(
            'unknown source: %s. This file only uses UCI.' % source
        )

    try:
        cont, cat_df, ref = _from_uci(key)
    except Exception as error:
        raise RuntimeError(
            'Could not get dataset %d (%s) from UCI. '
            'If you are offline, run download_all_datasets() when you have '
            'a connection and keep the folder %s next to this file. '
            'Original error: %s: %s'
            % (id, display, DATASETS_DIR, type(error).__name__, error)
        )

    _save_dataset_to_disk(id, cont, cat_df, ref, nClusters, display)
    _RAW_CACHE[id] = [cont, cat_df, list(ref), nClusters, display]
    return path


def download_all_datasets(force=False):
    """
    Download and save locally every registered dataset (ids 1 to 49).

    If a download fails, the function goes on with the others and returns a
    summary. Once all of them are saved, the experiments run offline.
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
            status = 'local' if already_local else 'saved'
            print(
                '[%02d/%02d] ID %02d - %s: %s'
                % (position, total, id, display, status)
            )
        except Exception as error:
            failed[id] = str(error)
            print(
                '[%02d/%02d] ID %02d - %s: FAILED - %s'
                % (position, total, id, display, error)
            )

    print('\nDatasets available locally: %d/%d' % (len(available), total))
    if failed:
        print('Failures: %s' % sorted(failed))
    else:
        print('All datasets are ready for offline use.')

    return {'available': available, 'failed': failed}


def repair_local_cache():
    """Rewrite old caches in a compatible format, without using the internet."""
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
            print('Dataset %02d: cache repaired' % id)
        except Exception as error:
            failed[id] = '%s: %s' % (type(error).__name__, error)
            print('Dataset %02d: read error (%s)' % (id, failed[id]))

    print('Repaired: %d | Missing: %d | Failed: %d' % (
        len(repaired), len(missing), len(failed)
    ))
    return {'repaired': repaired, 'missing': missing, 'failed': failed}


def _encode_frame(features, targets, cat_names):
    # Splits the continuous block (numeric matrix) from the categorical block
    # (DataFrame of text categories). Removes rows with missing continuous values.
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
            '[WARNING] Could not read the variable types from the UCI metadata: '
            f'{type(error).__name__}: {error}'
        )

    return cat


def _make_columns_unique(df):
    """Return a copy of the DataFrame with unique column names.

    Example:
        feature, feature, feature
    becomes:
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
    """Identify the types that must be treated as categorical."""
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
            f'[UCI:{name}] Duplicated columns found: '
            f'{duplicated_columns}. Their names will be adjusted.'
        )

    # After this step, feats[column] always returns a Series.
    feats = _make_columns_unique(feats)

    cat_names = set()

    # Keep the classification given by the UCI metadata even after renaming
    # the duplicated occurrences.
    for original_name, unique_name in zip(original_columns, feats.columns):
        if original_name in declared_categorical:
            cat_names.add(unique_name)

    # Checking by position avoids the error in which feats[c] returns a
    # DataFrame when more than one column had the same name.
    for position, column_name in enumerate(feats.columns):
        column = feats.iloc[:, position]
        if _is_categorical_dtype(column.dtype):
            cat_names.add(column_name)

    return _encode_frame(feats, targets, cat_names)



def _load(id):
    """Fetch from UCI; if that fails and there is a local cache on disk, use the cache.

    Priority: in-memory cache (current process) > UCI online > local disk cache
    (datasets/dataset_XX.pkl), used only as a fallback for transient network or
    UCI server errors.
    """
    if id not in _REGISTRY:
        raise ValueError('id %s is not in the dataset registry of datasets_real' % id)

    if id not in _RAW_CACHE:
        source, key, nClusters, display = _REGISTRY[id]
        if source != 'uci':
            raise ValueError('unknown source: %s' % source)
        print('[UCI] Downloading dataset %02d - %s...' % (id, display))
        try:
            cont, cat_df, ref = _from_uci(key)
        except ModuleNotFoundError as error:
            if error.name == 'ucimlrepo':
                raise RuntimeError(
                    'Install the package to download datasets from UCI: '
                    'python -m pip install ucimlrepo'
                ) from error
            raise
        except Exception as error:
            cache_path = _dataset_cache_path(id)
            if cache_path.exists():
                print(
                    '[WARNING] Could not download dataset %02d from UCI (%s: %s). '
                    'Using the local cache in %s.'
                    % (id, type(error).__name__, error, cache_path)
                )
                cont, cat_df, ref, nClusters, display = _load_dataset_from_disk(id)
            else:
                raise RuntimeError(
                    'Download of dataset %d (%s) from UCI failed: %s: %s'
                    % (id, display, type(error).__name__, error)
                ) from error
        _RAW_CACHE[id] = [cont, cat_df, list(ref), nClusters, display]

    cont, cat_df, ref, nClusters, display = _RAW_CACHE[id]
    return [cont.copy(), cat_df.copy(), list(ref), nClusters, display]
