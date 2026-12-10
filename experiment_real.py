"""Real-data experiments: the methods on the UCI datasets of datasets_real.py, under
several preprocessing conditions (scaler, PCA and whitening).

    run_once(indexData, mc, nRep, method, prep)      one method, one dataset, one condition
    sweep_and_summarize(indexData, methods, ...)     every condition x every method, one dataset
    compare_methods(indexData, methods, prep, ...)   every method under one fixed condition
    run_all(method, conditions, ...)                 one method on many datasets x conditions
    friedman_test(df)                                compares the conditions across datasets

The data are fixed, so the variability comes only from the random initial
prototypes: nRep initializations per replication (the run with the lowest J is
kept), repeated mc times. Every run_once starts from seed 42, so all methods get
the same initial prototypes, whatever ran before them in the same process.

Edit the configuration at the bottom and run this file, or use
experiment_real_parallel.py (one process per method) or
experiment_real_datasets_parallel.py (a process pool over methods x datasets x conditions).
"""
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from datasets_real import REAL_DATASETS, selectDataset
from methods.registry import AVAILABLE_METHODS, execute
from metrics import FUZZY_EXTRA, evaluate


SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# Output folder anchored at the location of this file, not at the folder Python
# was started from, so results_real always sits next to the script.
SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "results_real"


# ---------------------------------------------------------------------------
# Results files: one text file per dataset, results_real/<METHOD>/idXXX.txt
# (tab-separated, header line, one row per condition and method), like the
# results/<id>/<METHOD>.txt of the synthetic data. The summaries per method
# (summarize_sweep) are computed from it when needed and not stored.
# ---------------------------------------------------------------------------

def results_path(out_dir, indexData):
    return Path(out_dir) / f'id{int(indexData):03d}.txt'


def save_results(df, out_dir, indexData):
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(results_path(out_dir, indexData), sep='\t', index=False)


def load_results(path):
    return pd.read_csv(path, sep='\t')


# ---------------------------------------------------------------------------
# run_once: one method on one dataset under one preprocessing condition (prep).
# Returns a summary with means and standard deviations instead of only printing
# them. The real data are fixed; the variability comes from the initialization
# of the prototypes (nRep) and from the mc resamplings of those initializations.
# ---------------------------------------------------------------------------

def run_once(indexData, mc, nRep, method, prep=None, verbose=True):
    # Every run (method, dataset, condition) starts from seed 42: all methods get
    # the same initial prototypes, which do not depend on the previous runs of the
    # same process.
    np.random.seed(SEED)
    random.seed(SEED)
    exec_time = 0

    ari_scores, nmi_scores = [], []
    silhouette_scores, db_scores, fr_scores = [], [], []
    J_scores, m_scores = [], []
    time_scores, lambda_scores = [], []
    fuzzy_scores = {k: [] for k in FUZZY_EXTRA}

    dataName = None

    for i in range(mc):
        synthetic = selectDataset(indexData, prep)
        dataset = synthetic[0]
        ref = synthetic[1]
        nClusters = synthetic[2]
        dataName = synthetic[3]

        if i == 0 and verbose:
            print('----------------------------------------------------')
            print(f'Dataset: {dataName}')
            print(f'Method: {method}')

        # nRep sets of initial prototypes: indices of nClusters distinct objects.
        centersMC = np.zeros((nRep, nClusters))
        for c in range(nRep):
            centersMC[c] = random.sample(range(1, len(dataset)), nClusters)

        result = execute(nRep, dataset, centersMC, exec_time, method)
        exec_time += result['exec_time']

        L = result['bestL']
        U = result['bestM']

        # calculate_accuracy handles each metric that may be undefined on its own;
        # ARI/NMI are never discarded because of that.
        scores = evaluate(L, ref, U, dataset)
        metrics = [scores[k] for k in ['ARI', 'NMI', 'Silhouette', 'Davies-Bouldin', 'FR']]
        for k in FUZZY_EXTRA:
            fuzzy_scores[k].append(scores[k])

        metrics = metrics + [result['Jmin']] + [result['bestPar']]

        ari_scores.append(metrics[0])
        nmi_scores.append(metrics[1])
        silhouette_scores.append(metrics[2])
        db_scores.append(metrics[3])
        fr_scores.append(metrics[4])
        J_scores.append(result['Jmin'])
        m_scores.append(result['bestPar'])
        time_scores.append(result['total_time'])
        lambda_scores.append(result['lambda'])

        if verbose:
            print(f'MC: {i+1}/{mc}')

    # Interpretation indices of the IMFCM variants (only shown for a single replication).
    if verbose and result['indices'] is not None and mc == 1:
        print(result['indices'])

    summary = {
        'dataset': dataName,
        'id': indexData,
        'method': method,
        'mean_ari': np.nanmean(ari_scores), 'sd_ari': np.nanstd(ari_scores),
        'mean_nmi': np.nanmean(nmi_scores), 'sd_nmi': np.nanstd(nmi_scores),
        'mean_silhouette': np.nanmean(silhouette_scores), 'sd_silhouette': np.nanstd(silhouette_scores),
        'mean_db': np.nanmean(db_scores), 'sd_db': np.nanstd(db_scores),
        'mean_fr': np.nanmean(fr_scores), 'sd_fr': np.nanstd(fr_scores),
        # fuzzy ARI, fuzzy Jaccard (Anderson et al. 2010) and fuzzy silhouette (Campello & Hruschka 2006)
        'mean_fari': np.nanmean(fuzzy_scores['FARI']), 'sd_fari': np.nanstd(fuzzy_scores['FARI']),
        'mean_fjaccard': np.nanmean(fuzzy_scores['FJaccard']), 'sd_fjaccard': np.nanstd(fuzzy_scores['FJaccard']),
        'mean_fsilhouette': np.nanmean(fuzzy_scores['FSilhouette']),
        'sd_fsilhouette': np.nanstd(fuzzy_scores['FSilhouette']),
        'mean_J': np.nanmean(J_scores), 'sd_J': np.nanstd(J_scores),
        # CPU seconds of the nRep initializations, and lambda of RMFCM / Auto_RMFCM (NaN otherwise)
        'mean_time': np.mean(time_scores),
        'lambda': np.nan if np.all(np.isnan(lambda_scores)) else np.nanmean(lambda_scores),
    }

    if verbose:
        print(f"Mean ARI: {summary['mean_ari']} ({summary['sd_ari']})")
        print(f"Mean NMI: {summary['mean_nmi']} ({summary['sd_nmi']})")
        print(f"Mean FR:  {summary['mean_fr']} ({summary['sd_fr']})")

    return summary


# ---------------------------------------------------------------------------
# Preprocessing conditions (staged design)
#
# Stage 1: compares the scalers on the full space, without PCA.
# Stage 2: fixes the best scaler and varies the variance kept by the PCA and the
#          whitening. variance=None keeps the full scaled space, as the reference
#          within the stage.
# The projection onto two components (variance=2) is reserved for visualization
# through viz_prep and is not scored.
# ---------------------------------------------------------------------------

def stage1_conditions():
    return [
        ("original", None),
        ("standard", {'scaler': 'standard'}),
        ("robust", {'scaler': 'robust'}),
        ("yeojohnson", {'scaler': 'yeojohnson'}),
    ]


def stage2_conditions(scaler='standard'):
    conds = []
    for var in [0.90, 0.95, 0.99, None]:
        whiten_options = [False, True] if var is not None else [False]
        for whiten in whiten_options:
            tag_var = 'full' if var is None else var
            name = f"{scaler}|pca={tag_var}|whiten={whiten}"
            conds.append((name, {'scaler': scaler, 'variance': var, 'whiten': whiten}))
    return conds


def viz_prep(scaler='standard'):
    # Only for visualization (plot_scatter in experiment_synthetic.py), never for metrics.
    return {'scaler': scaler, 'variance': 2, 'whiten': True}


def preprocessing_conditions(scalers=('standard', 'robust', 'yeojohnson'),
                             variances=(0.90, 0.95, 0.99),
                             whitens=(False, True)):
    # Sequence of items 3 to 9, as a product of factors:
    #   scaler (3 StandardScaler, 4 RobustScaler, 5 Yeo-Johnson)
    #   x PCA after the transformation (6) keeping 90/95/99% of the variance (7)
    #   x whitening tested separately (9)
    # The projection onto two components (item 8) is left out: it is only for
    # visualization, obtained with viz_prep, and is never scored.
    conds = []
    for scaler in scalers:
        for var in variances:
            for whiten in whitens:
                name = f"{scaler}|pca={var}|whiten={whiten}"
                conds.append((name, {'scaler': scaler, 'variance': var, 'whiten': whiten}))
    return conds


def study_conditions():
    # The 9 conditions of the real-data study, used by experiment_real_parallel.py and
    # experiment_real_datasets_parallel.py:
    #   1-8: scaler (standard, Yeo-Johnson) x PCA with 2 or 5 components x whitening
    #        (no, yes) (the 8 conditions expected by analysis_real.py);
    #   9:   z-score (standard) on all the variables, without PCA.
    # Condition 9 is last, so the numbers of conditions 1-8 (and their logs) keep.
    conds = preprocessing_conditions(
        scalers=('standard', 'yeojohnson'),
        variances=([2, 5]),
        whitens=(False, True),
    )
    conds += preprocessing_conditions(scalers=('standard',), variances=(None,), whitens=(False,))
    return conds


# ---------------------------------------------------------------------------
# Sweep over real datasets x conditions
# ---------------------------------------------------------------------------

def run_all(method, conditions, mc, nRep, datasets=None, out_csv=None):
    datasets = REAL_DATASETS if datasets is None else datasets
    rows = []

    for indexData in datasets:
        for cond_name, prep in conditions:
            print('====================================================')
            print(f'Dataset id {indexData} | Condition: {cond_name}')
            summary = run_once(indexData, mc, nRep, method, prep, verbose=True)
            summary['condition'] = cond_name
            rows.append(summary)

    df = pd.DataFrame(rows)
    if out_csv is not None:
        os.makedirs(os.path.dirname(out_csv), exist_ok=True) if os.path.dirname(out_csv) else None
        df.to_csv(out_csv, index=False)
        print(f'Results saved to {out_csv}')
    return df


# ---------------------------------------------------------------------------
# Statistical comparison of the conditions (Friedman and, if available, Nemenyi)
# Blocks = datasets; treatments = conditions. Default metric: mean_ari.
# ---------------------------------------------------------------------------

def friedman_test(df, metric='mean_ari'):
    from scipy.stats import friedmanchisquare

    table = df.pivot(index='id', columns='condition', values=metric).dropna(axis=0)
    if table.shape[1] < 3:
        print('The Friedman test needs at least 3 conditions.')
        return None

    samples = [table[c].values for c in table.columns]
    stat, p = friedmanchisquare(*samples)
    print(f'Friedman ({metric}): statistic={stat:.4f}, p={p:.4g}')

    mean_ranks = table.rank(axis=1, ascending=False).mean(axis=0)
    print('Mean rank per condition (1 = best):')
    print(mean_ranks.sort_values())

    nemenyi = None
    try:
        import scikit_posthocs as sp
        nemenyi = sp.posthoc_nemenyi_friedman(table.values)
        nemenyi.index = table.columns
        nemenyi.columns = table.columns
        print('Nemenyi post-hoc test (pairwise p-values):')
        print(nemenyi)
    except ImportError:
        print('scikit-posthocs is not installed: install it for the Nemenyi post-hoc test.')

    return {'stat': stat, 'p': p, 'mean_ranks': mean_ranks, 'nemenyi': nemenyi}


# ---------------------------------------------------------------------------
# Comparison of the methods on one dataset
#
# Fixes the dataset and the preprocessing condition (prep) and runs every method
# under the same conditions, returning a table sorted by mean ARI.
# ---------------------------------------------------------------------------

def compare_methods(indexData, methods, prep, mc, nRep, out_csv=None):
    rows = []
    for method in methods:
        print('====================================================')
        print(f'Dataset id {indexData} | Method: {method}')
        summary = run_once(indexData, mc, nRep, method, prep, verbose=True)
        rows.append(summary)

    df = pd.DataFrame(rows)

    cols = ['method', 'dataset', 'mean_ari', 'sd_ari', 'mean_nmi', 'sd_nmi',
            'mean_fr', 'sd_fr', 'mean_silhouette', 'mean_db', 'mean_J']
    df = df[[c for c in cols if c in df.columns]]
    df = df.sort_values('mean_ari', ascending=False).reset_index(drop=True)

    dataName = df['dataset'].iloc[0] if len(df) else str(indexData)
    print('\n====================================================')
    print(f'Comparison of the methods | Dataset: {dataName}')
    print('(sorted by mean ARI, from best to worst)')
    print(df.to_string(index=False))

    if out_csv is not None:
        if os.path.dirname(out_csv):
            os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        df.to_csv(out_csv, index=False)
        print(f'Comparison saved to {out_csv}')

    return df


# ---------------------------------------------------------------------------
# Sweep of the preprocessing sequence (items 3 to 9) on one dataset, with a
# summary per method at the end.
#
# For the given dataset, loops over each condition of the sequence and, inside
# it, over each method. At the end, the results are summarized per method:
#   - best condition of each method and the corresponding ARI;
#   - mean ARI of the method over all conditions;
#   - condition x method table (mean ARI), to see what helps each method.
# ---------------------------------------------------------------------------

def summarize_sweep(df):
    """Summary per method of a sweep, ignoring the conditions that failed (NaN ARI).

    Returns (summary, pivot): the best condition of each method with its scores and
    the mean ARI over the conditions, and the condition x method table of mean ARI.
    """
    scored = df.dropna(subset=['mean_ari'])
    best = scored.loc[scored.groupby('method')['mean_ari'].idxmax()]
    best = best[['method', 'condition', 'mean_ari', 'sd_ari', 'mean_nmi', 'mean_fr']]
    best = best.rename(columns={'condition': 'best_condition',
                                'mean_ari': 'best_ari',
                                'sd_ari': 'best_sd_ari',
                                'mean_nmi': 'best_nmi',
                                'mean_fr': 'best_fr'})
    avg = (scored.groupby('method')['mean_ari'].mean()
           .reset_index().rename(columns={'mean_ari': 'avg_ari_conditions'}))
    summary = best.merge(avg, on='method')
    summary = summary.sort_values('best_ari', ascending=False).reset_index(drop=True)

    pivot = df.pivot_table(index='condition', columns='method', values='mean_ari')
    return summary, pivot


def sweep_and_summarize(indexData, methods, mc, nRep, conditions=None, out_dir=None):
    """Run every condition x every method on one dataset and print the summary per method.

    With out_dir, also writes <out_dir>/idXXX.txt (one row per condition and method,
    read by analysis_real.py; see save_results).
    """
    conditions = preprocessing_conditions() if conditions is None else conditions

    rows = []
    for cond_name, prep in conditions:                 # loop over the sequence
        for method in methods:
            print('====================================================')
            print(f'Dataset id {indexData} | Condition: {cond_name} | Method: {method}')
            summary = run_once(indexData, mc, nRep, method, prep, verbose=True)
            summary['condition'] = cond_name
            rows.append(summary)

    df = pd.DataFrame(rows)
    dataName = df['dataset'].iloc[0] if len(df) else str(indexData)

    summary, pivot = summarize_sweep(df)

    print('\n====================================================')
    print(f'Summary per method | Dataset: {dataName}')
    print('(best condition of each method, sorted by best ARI)')
    print(summary.to_string(index=False))
    print('\nMean ARI per condition x method:')
    print(pivot.to_string())

    if out_dir is not None:
        save_results(df, out_dir, indexData)
        print(f'\nResults saved to {results_path(out_dir, indexData)}')

    return df, summary, pivot


if __name__ == "__main__":
    # =======================================================================
    # CONFIGURATION: edit this section to choose what runs.
    # =======================================================================

    # 1) Methods to compare, chosen from AVAILABLE_METHODS (methods/registry.py):
    #    FCM, FCM_CM, FCM_D, FCM_MFCM, FCM_Mahalanobis, FCM_MahalanobisFisher,
    #    FCM_PFCV, FCM_S, FCM_SM, FCM_WD, GG, GK, IMFCM, IMFCM2, IMFCM3, IMFCM4,
    #    IMFCM_PSO, IMFCM_PSO2, IMFCM_g (GPU), KMeans, MFCM, RMFCM (lambda = 1e-3),
    #    Auto_RMFCM and RMFCM_<lambda> (grid, e.g. RMFCM_0.0001)
    #METHODS = ['IMFCM', 'IMFCM2', 'IMFCM3', 'FCM_D', 'FCM_S', 'GK', 'FCM', 'MFCM', 'FCM_MFCM', 'FCM_WD']
    METHODS = ['IMFCM2']

    # 2) Real datasets to use, chosen from REAL_DATASETS (ids 1 to 49; the full list
    #    is printed by datasets_real.list_datasets()). Examples:
    #    1 Heart Statlog | 2 Ionosphere | 6 Sonar | 7 WDBC | 8 Wine | 9 Zoo |
    #    10 Iris | 11 Glass | 12 Balance Scale | 27 Dermatology | 29 Haberman Survival
    DATASETS = list(range(8,9))

    # 3) Repetitions.
    mc = 1        # resamplings of the initial prototypes (external variability)
    nRep = 200    # initializations per resampling (the best J is kept)

    # 4) Preprocessing sequence (items 3 to 9). Adjust the factors to reduce the
    #    cost. The default product has 3x3x2 = 18 conditions.
    CONDITIONS = preprocessing_conditions(
        #scalers=('standard','yeojohnson'),
        #variances=([2,5]),
        #whitens=(False, True),
        scalers=(['standard']),
        variances=([None]),
        whitens=([False]),
    )

    # 5) True writes the results (results_real/idXXX.txt) to results_real/.
    SAVE_CSV = False

    # =======================================================================
    # RUN: for each dataset, loop over the sequence and, at the end, summarize
    # the results per method.
    # =======================================================================
    start = time.time()

    for indexData in DATASETS:
        sweep_and_summarize(indexData, METHODS, mc, nRep,
                            conditions=CONDITIONS, out_dir=str(RESULTS_DIR) if SAVE_CSV else None)

    end = time.time()
    print(f'\nTotal time: {end - start:.1f}s')

    # -----------------------------------------------------------------------
    # Item 8: projection onto two components, only for visualization (never
    # scored). Pair it with plot_scatter of experiment_synthetic.py, for example:
    #   from experiment_synthetic import plot_scatter
    #   for indexData in DATASETS:
    #       X, ref, _, _ = selectDataset(indexData, viz_prep('standard'))
    #       plot_scatter(X, ref, RESULTS_DIR / f"viz_id{indexData}.png")   # saved, no window

    # -----------------------------------------------------------------------
    # ALTERNATIVE: comparison of the methods under ONE fixed condition.
    #   PREP = {'scaler': 'standard'}
    #   for indexData in DATASETS:
    #       compare_methods(indexData, METHODS, PREP, mc, nRep,
    #                       out_csv=str(RESULTS_DIR / f"compare_methods_id{indexData}.csv"))
