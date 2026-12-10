"""Synthetic-data experiments (Monte Carlo design).

A method is run on samples of a dataset of datasets_synthetic.py and scored with ARI,
NMI, Silhouette, Davies-Bouldin and the fuzzy Rand index (FR):

    experiment(indexData, mc, nRep, method)               fuzzifier fixed at m = 2
    experiment_parM(indexData, mc, nRep, method, list_m)  one run per value of m

Each of the mc Monte Carlo replications draws a new sample of the dataset (the
synthetic generators are random; the real datasets 4-22 are fixed), picks nRep
random sets of initial prototypes, runs the method from each one (execute, in
methods/registry.py) and keeps the run with the lowest objective function J.
The scores of that run are the result of the replication.

Outputs (folder results/ next to this file):
    results/<id>/<method>.txt          one row per replication (save_results=True)
    results/<id>_m/<method>_<10m>.txt  experiment_parM, one file per value of m
    results/<id>.png                   scatter plot of the first sample (save_plot=True)

Figures are only saved, never shown, so a run never stops waiting for a window.

Run this file to try the configuration at the bottom. To run many methods at
once, use experiment_synthetic_parallel.py (one process per method).
"""
import os
import random
import time
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from datasets_synthetic import selectDataset
from methods.registry import AVAILABLE_METHODS, execute
from metrics import FUZZY_EXTRA, calculate_accuracy, evaluate


SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# Output folder next to this file, not in the folder Python was started from.
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def experiment(indexData, mc, nRep, method, temPCA=False, save_plot=True, save_results=False,
               results_dir=None):
    """Monte Carlo experiment of one method on one dataset, with the fuzzifier m = 2.

    indexData     dataset id (see datasets_synthetic.py)
    mc            number of Monte Carlo replications (a new sample of the dataset each time)
    nRep          random initializations per replication (the run with the lowest J is kept)
    method        method name, one of AVAILABLE_METHODS (methods/registry.py)
    temPCA        project the real datasets (ids 4-22) onto two principal components
    save_plot     save a scatter plot of the first sample as results/<id>.png (no window opens)
    save_results  write the scores of every replication to results/<id>/<method>.txt
    results_dir   output folder (default: results/ next to this file)

    Prints the mean and standard deviation of every score and returns the result of
    execute() for the last replication.
    """
    results_dir = Path(results_dir) if results_dir is not None else RESULTS_DIR
    exec_time = 0

    ari_scores = []
    nmi_scores = []
    silhouette_scores = []
    db_scores = []
    fr_scores = []
    J_scores = []
    m_scores = []

    results_list = []

    # The samples come from a stream of np.random of their own: the state after each
    # sample is kept and restored before the next one, so a method that draws from
    # np.random (GK initializes its memberships with it) does not change the following
    # samples. Every method then gets the same B samples, and the comparisons can be
    # paired by replication. For the methods that do not use np.random the samples are
    # the same as with a single shared stream.
    data_state = np.random.get_state()

    for i in range(mc):
        np.random.set_state(data_state)
        synthetic = selectDataset(indexData, temPCA)
        data_state = np.random.get_state()
        dataset = synthetic[0]
        ref = synthetic[1]
        nClusters = synthetic[2]
        dataName = synthetic[3]

        if i == 0:
            print('----------------------------------------------------')
            print(f'Dataset: {dataName}')
            print(f'Method: {method}')
            if save_plot:
                plot_scatter(dataset, ref, results_dir / f"{indexData}.png")

        # nRep sets of initial prototypes: indices of nClusters distinct objects.
        centersMC = np.zeros((nRep, nClusters))

        for c in range(nRep):
            centersMC[c] = random.sample(range(1, len(dataset)), nClusters)

        result = execute(nRep, dataset, centersMC, exec_time, method)
        exec_time += result['exec_time']

        L = result['bestL']
        U = result['bestM']

        scores = evaluate(L, ref, U, dataset)
        metrics = [scores[k] for k in ['ARI', 'NMI', 'Silhouette', 'Davies-Bouldin', 'FR']]
        # Population centers, when the generator gives them (ids 47-50): prototype error E_V.
        centers = synthetic[4] if len(synthetic) > 4 and isinstance(synthetic[4], np.ndarray) else None
        ev = prototype_error(centers, induced_prototypes(dataset, U)) if centers is not None else np.nan
        metrics = metrics + [result['Jmin'], result['bestPar'], result['total_time'], result['lambda'], ev]
        metrics = metrics + [scores[k] for k in FUZZY_EXTRA]   # fuzzy ARI, fuzzy Jaccard, fuzzy silhouette

        ari_scores.append(metrics[0])
        nmi_scores.append(metrics[1])
        silhouette_scores.append(metrics[2])
        db_scores.append(metrics[3])
        fr_scores.append(metrics[4])
        J_scores.append(result['Jmin'])
        m_scores.append(result['bestPar'])

        results_list.append(metrics)

        print(f'MC: {i+1}/{mc}')

        print(metrics[0], metrics[1], metrics[4])

    # Interpretation indices of the IMFCM variants (only shown for a single replication).
    if result['indices'] is not None and mc == 1:
        print(result['indices'])

    if save_results:
        save_metrics_to_file(indexData, method, results_list, results_dir)

    mean_ari = np.mean(ari_scores)
    sd_ari = np.std(ari_scores)
    mean_nmi = np.mean(nmi_scores)
    sd_nmi = np.std(nmi_scores)
    mean_silhouette = np.mean(silhouette_scores)
    sd_silhouette = np.std((silhouette_scores))
    mean_db = np.mean(db_scores)
    sd_db = np.std(db_scores)
    mean_fr = np.mean(fr_scores)
    sd_fr = np.std(fr_scores)
    mean_J = np.mean(J_scores)
    sd_J = np.std(J_scores)
    mean_m = np.mean(m_scores)
    sd_m = np.std(m_scores)

    print(f'Mean ARI: {mean_ari} ({sd_ari})')
    print(f'Mean NMI: {mean_nmi} ({sd_nmi})')
    print(f'Mean Silhouette: {mean_silhouette} ({sd_silhouette})')
    print(f'Mean Davies-Bouldin: {mean_db} ({sd_db})')
    print(f'Mean FR: {mean_fr} ({sd_fr})')
    print(f'Mean J: {mean_J} ({sd_J})')
    print(f'Mean m: {mean_m} ({sd_m})')


    return result


def experiment_parM(indexData, mc, nRep, method, list_m, results_dir=None):
    """Same as experiment(), repeated for every fuzzifier value m in list_m.

    Writes one file per value of m with the scores of the mc replications,
    results/<id>_m/<method>_<10*m>.txt (for example, m = 1.1 -> IMFCM4_11.txt).
    Returns the execute() result of the last run.
    """
    results_dir = Path(results_dir) if results_dir is not None else RESULTS_DIR
    exec_time = 0

    results_list_m = []

    for m in list_m:

        print('----------------------------------------------------')
        print(f'parM={m}')

        ari_scores = []
        nmi_scores = []
        silhouette_scores = []
        db_scores = []
        fr_scores = []
        J_scores = []
        results_list = []

        for i in range(mc):
            # np.random.seed(i + int(time.time()))
            # random.seed(i + int(time.time()))

            synthetic = selectDataset(indexData)
            dataset = synthetic[0]
            ref = synthetic[1]
            nClusters = synthetic[2]
            dataName = synthetic[3]

            if i == 0:
                print(f'Dataset: {dataName}')
                print(f'Method: {method}')
                # plot_scatter(dataset, ref)


            centersMC = np.zeros((nRep, nClusters))

            for c in range(nRep):
                centersMC[c] = random.sample(range(1, len(dataset)), nClusters)

            result = execute(nRep, dataset, centersMC, exec_time, method, m)
            exec_time += result['exec_time']

            L = result['bestL']
            U = result['bestM']

            metrics = calculate_accuracy(L, ref, U, dataset)
            metrics = metrics + [result['Jmin']] + [result['bestPar']]

            ari_scores.append(metrics[0])
            nmi_scores.append(metrics[1])
            silhouette_scores.append(metrics[2])
            db_scores.append(metrics[3])
            fr_scores.append(metrics[4])
            J_scores.append(result['Jmin'])

            results_list.append(metrics)

            print(f'MC: {i+1}/{mc}')

        mean_ari = np.mean(ari_scores)
        mean_nmi = np.mean(nmi_scores)
        mean_silhouette = np.mean(silhouette_scores)
        mean_db = np.mean(db_scores)
        mean_fr = np.mean(fr_scores)
        mean_J = np.mean(J_scores)

        results_list_m.append([mean_ari, mean_nmi, mean_silhouette, mean_db, mean_fr, mean_J])

        # One file per value of m with the mc runs (e.g. m=1.1 -> IMFCM2_11.txt)
        save_metrics_to_file(str(indexData)+'_m', f'{method}_{int(round(m * 10))}', results_list, results_dir)

    # Older format: a single file with one row of means per value of m.
    #save_metrics_to_file(str(indexData)+'_m', method, results_list_m, results_dir)

    return result


SCATTER_AXES = ["$x$", "$y$", "$z$"]
SCATTER_MARKERS = ["o", "s", "^", "D", "v", "P"]
SCATTER_COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]
SCATTER_PANEL = 2.3  # inches per panel
SCATTER_STYLE = {
    "font.size": 9, "axes.labelsize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 9, "axes.grid": True, "grid.color": "0.88", "grid.linewidth": 0.6,
    "axes.edgecolor": "0.3", "axes.linewidth": 0.8, "font.family": "serif",
    "mathtext.fontset": "cm", "axes.facecolor": "white", "figure.facecolor": "white",
}


def scatter_panel(ax, data, labels, x_idx, y_idx):
    """Draw one pair of variables, with one color and marker per class."""
    names = SCATTER_AXES if data.shape[1] <= 3 else [f"$x_{{{i + 1}}}$" for i in range(data.shape[1])]
    for k, label in enumerate(np.unique(labels)):
        mask = labels == label
        ax.scatter(data[mask, x_idx], data[mask, y_idx], s=14,
                   marker=SCATTER_MARKERS[k % len(SCATTER_MARKERS)],
                   c=SCATTER_COLORS[k % len(SCATTER_COLORS)],
                   edgecolors="black", linewidths=0.3, alpha=0.75, label=f"Class {k + 1}")
    ax.set_xlabel(names[x_idx])
    ax.set_ylabel(names[y_idx])


def plot_scatter(synthetic, data_ref, save_path=None):
    """
    One panel per pair of variables: 1x1 for 2 variables and 1x3 for 3 variables
    (up to 3 panels per row for more variables), with a single legend on top.

    With save_path, the figure is saved there (e.g. results/<id>.png) and closed, so the
    run never waits for a window. Without it, the figure is returned to the caller.
    """
    synthetic = np.asarray(synthetic)
    data_ref = np.asarray(data_ref)
    pairs = list(combinations(range(synthetic.shape[1]), 2))
    cols = min(3, len(pairs))
    rows = -(-len(pairs) // cols)
    n_classes = len(np.unique(data_ref))
    legend_cols = n_classes if cols > 1 else min(2, n_classes)
    legend_height = 0.13 + 0.2 * -(-n_classes // legend_cols)

    with plt.rc_context(SCATTER_STYLE):
        fig, axes = plt.subplots(rows, cols, figsize=(cols * SCATTER_PANEL, rows * SCATTER_PANEL + legend_height),
                                 squeeze=False)
        for ax, (x_idx, y_idx) in zip(axes.flat, pairs):
            scatter_panel(ax, synthetic, data_ref, x_idx, y_idx)
        for ax in axes.flat[len(pairs):]:
            ax.remove()

        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=legend_cols, frameon=False,
                   bbox_to_anchor=(0.5, 1.0), markerscale=1.6, handletextpad=0.2, columnspacing=1.0)
        fig.tight_layout(rect=(0, 0, 1, 1 - legend_height / fig.get_figheight()))

        if save_path is None:
            return fig  # the caller shows or saves it

        # Save and close, never plt.show(): a figure window would stop the run until it is closed.
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
        print(f"Figure saved to {save_path}")
        return None


def induced_prototypes(data, U, parM=2.0):
    """Prototypes induced by the membership matrix: v_i = sum_k u_ik^m x_k / sum_k u_ik^m."""
    W = np.asarray(U, dtype=float) ** parM
    return (W.T @ np.asarray(data, dtype=float)) / W.sum(axis=0)[:, np.newaxis]


def prototype_error(centers, prototypes):
    """E_V: sum of the Euclidean distances between the population centers and the
    prototypes, under the optimal matching of clusters."""
    from scipy.optimize import linear_sum_assignment
    cost = np.linalg.norm(centers[:, np.newaxis, :] - prototypes[np.newaxis, :, :], axis=2)
    rows, cols = linear_sum_assignment(cost)
    return float(cost[rows, cols].sum())


METRIC_COLUMNS = ["ARI", "NMI", "Silhouette", "Davies-Bouldin", "FR", "J", "m", "time", "lambda", "EV",
                  "FARI", "FJaccard", "FSilhouette"]


def save_metrics_to_file(indexData, method, results_list, results_dir=None):
    """Write one row per replication to results/<indexData>/<method>.txt, with the columns
    ARI, NMI, Silhouette, Davies-Bouldin, FR, J, m and, for experiment(), time (CPU seconds
    of the nRep initializations), lambda (RMFCM / Auto_RMFCM), EV (prototype error) and the
    fuzzy scores FARI (fuzzy ARI), FJaccard (fuzzy Jaccard) and FSilhouette (fuzzy silhouette)."""
    results_dir = Path(results_dir) if results_dir is not None else RESULTS_DIR
    filename = results_dir / str(indexData) / f"{method}.txt"
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    n_columns = len(results_list[0]) if results_list else 7
    with open(filename, "w") as f:
        f.write("\t".join(METRIC_COLUMNS[:n_columns]) + "\n")
        for metrics in results_list:
            f.write("\t".join(map(str, metrics)) + "\n")
    print(f"Metrics saved to {filename}")




if __name__ == "__main__":
    # =======================================================================
    # CONFIGURATION: edit this section to choose what runs.
    # =======================================================================
    mc = 1            # Monte Carlo replications (a new sample of the dataset each time)
    nRep = 200        # random initializations per replication (the lowest J is kept)
    indexData = 27    # dataset id (see datasets_synthetic.py)
    # Methods to run, chosen from AVAILABLE_METHODS (methods/registry.py). Examples:
    # methods = ['IMFCM', 'FCM_D', 'FCM_S', 'GK', 'FCM', 'MFCM', 'FCM_MFCM', 'FCM_WD']
    # methods = ['FCM_D', 'FCM_S', 'GK', 'FCM', 'MFCM', 'FCM_MFCM', 'FCM_WD', 'RMFCM', 'Auto_RMFCM']
    #   (scenarios S1-S4 of the RMFCM study are ids 47-50; the lambda grid is RMFCM_<lambda>)
    # methods = ['FCM_D', 'FCM_S', 'FCM_PFCV', 'GG', 'GK', 'FCM', 'MFCM', 'FCM_WD', 'FCM_Mahalanobis', 'FCM_CM', 'FCM_SM', 'FCM_MahalanobisFisher']
    methods = ['IMFCM2']
    save_plot = True       # save a scatter plot of the first sample as results/<id>.png
    save_results = False   # write the scores to results/<id>/<method>.txt

    print('Available methods:', ', '.join(AVAILABLE_METHODS))
    start = time.time()
    for m in methods:
        experiment(indexData, mc, nRep, m, temPCA=False, save_plot=save_plot, save_results=save_results)
        # experiment_parM(indexData, mc, nRep, m, [1.1, 1.3, 1.5, 1.7, 2, 2.2, 2.5, 2.7, 3, 3.2, 3.5, 3.7, 4, 4.3, 4.5, 4.7, 5])
    end = time.time()
    print(f'Total time: {end - start:.1f}s')
