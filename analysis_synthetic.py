# -*- coding: utf-8 -*-
"""
Statistical analysis and plots of the synthetic experiments (the files in results/).

    collect_txt                     reads results/<dataset>/<method>.txt of several methods
    collect_statistics              mean and standard deviation of every metric
    wilcoxon_test                   signed-rank test of one method against each of the others
    wilcoxon_ranksum_test           rank-sum test with Holm's correction (independent samples)
    pairwise_report                 Wilcoxon signed-rank (Holm), wins/ties/losses with the sign
                                    test and Bayesian signed-rank test of the proposed methods
                                    against the others (statistical_tests.py, as in analysis_real.py)
    load_m_results                  results of a fuzzifier sweep (results/<dataset>_m/)
    plot_metrics                    ARI, NMI and FR as a function of m
    plot_analysis_J3, plot_analysis_J_all   J(m) and its derivatives
    plot_nemenyi_test               critical difference diagrams (Nemenyi, statistical_tests.py)
    print_latex_tables_statistics   LaTeX tables with mean and standard deviation

Every figure is saved under results/ (results/<dataset>_m/ for the plots against m,
results/<dataset>/ for the Nemenyi diagrams and pairwise tables) and closed, never shown, so the script
never stops waiting for a window.

The replications are paired: experiment_synthetic.py gives every method the same samples
(GK included), so the replications are the blocks of the Friedman/Nemenyi and paired tests.

Created on Fri Feb 14 13:09:43 2025

@author: Bruno Pimentel
"""

import os
from pathlib import Path

import pandas as pd
import numpy as np
from scipy.stats import wilcoxon, ranksums
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import statistical_tests as st


# Folder written by experiment_synthetic.py (next to this file).
RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Metrics saved by experiment_synthetic.py; for these lower is better.
METRICS = ["ARI", "NMI", "FR", "FARI", "FJaccard", "FSilhouette", "Silhouette", "Davies-Bouldin", "EV"]
LOWER_IS_BETTER = {"Davies-Bouldin", "EV"}

M_VALUES = [1.1, 1.3, 1.5, 1.7, 2, 2.2, 2.5, 2.7, 3, 3.2, 3.5, 3.7, 4, 4.3, 4.5, 4.7, 5]


def collect_txt(dataset, methods, desired_metrics=("ARI", "NMI", "FR", "FARI", "FJaccard", "FSilhouette")):
    """Read results/<dataset>/<method>.txt of every method in `methods`.

    Returns {method: DataFrame with one row per Monte Carlo replication and one
    column per metric in desired_metrics}.
    """
    base_dir = RESULTS_DIR / str(dataset)
    results = {}
    for file_name in os.listdir(base_dir):
        if file_name.endswith(".txt"):
            algorithm = os.path.splitext(file_name)[0]  # the file name is the algorithm name
            if algorithm in methods:
                file_path = os.path.join(base_dir, file_name)
                with open(file_path, "r") as f:
                    lines = f.readlines()

                # Metric names and values
                metrics = lines[0].strip().split()
                values = np.loadtxt(file_path, delimiter="\t", skiprows=1)

                # Make sure the values are two-dimensional
                if values.ndim == 1:
                    values = values.reshape(1, -1)

                # Keep only the desired metrics
                kept_columns = [m for m in metrics if m in desired_metrics]
                indices = [metrics.index(m) for m in kept_columns]
                kept_values = values[:, indices]

                # Store in the dictionary
                results[algorithm] = pd.DataFrame(kept_values, columns=kept_columns)

    return results

def collect_statistics(results):
    """Mean and standard deviation of every metric: {method: DataFrame (metric x [Mean, Standard deviation])}."""
    statistics = {}

    for algorithm, df in results.items():
        # Compute the statistics
        stats = {
            "Mean": df.mean(),
            "Standard deviation": df.std()
        }

        # Store in the dictionary
        statistics[algorithm] = pd.DataFrame(stats)

    return statistics

def wilcoxon_test(results, method='IMFCM'):
    """Wilcoxon signed-rank test of `method` against every other method, per metric.

    Returns {metric: {algorithm: p-value}}.
    """
    if method not in results:
        raise ValueError(f"Method {method} was not found in the results.")

    df_ref = results[method]
    metrics = df_ref.columns

    p_values_metrics = {}

    for metric in metrics:
        p_values = {}
        reference = df_ref[metric]

        for algorithm, df in results.items():
            if algorithm != method and metric in df.columns:
                stat, p = wilcoxon(reference, df[metric])
                p_values[algorithm] = p

        p_values_metrics[metric] = p_values

    return p_values_metrics


def holm(p_values):
    """Holm adjustment for a dictionary {name: p}; returns {name: adjusted p}."""
    names = sorted(p_values, key=p_values.get)
    k = len(names)
    adjusted, running_max = {}, 0.0
    for i, name in enumerate(names):
        running_max = max(running_max, min(1.0, (k - i) * p_values[name]))
        adjusted[name] = running_max
    return adjusted


def wilcoxon_ranksum_test(results, method='IMFCM'):
    """
    Two-sided Wilcoxon rank-sum test of `method` against each other algorithm,
    per metric, with Holm's adjustment over the comparisons of each metric.
    Kept for results produced before the replications were paired (then GK consumed
    the generator that draws the samples); for paired results prefer wilcoxon_test
    or pairwise_report.
    Returns {metric: {algorithm: (p_holm, sign)}}, with sign +1 if `method`
    has the larger median and -1 if it has the smaller one.
    """
    df_ref = results[method]
    output = {}
    for metric in df_ref.columns:
        raw_p, signs = {}, {}
        for algorithm, df in results.items():
            if algorithm == method or metric not in df.columns:
                continue
            raw_p[algorithm] = ranksums(df_ref[metric], df[metric]).pvalue
            signs[algorithm] = int(np.sign(df_ref[metric].median() - df[metric].median()))
        p_holm = holm(raw_p)
        output[metric] = {a: (p_holm[a], signs[a]) for a in raw_p}
    return output


def load_m_results(dataset, method='IMFCM'):
    """
    Returns a DataFrame with one row per value of m (means of the metrics and of J).
    Uses the files {method}_{m*10}.txt (one per m, with the Monte Carlo runs) when
    they exist; otherwise reads the summary {method}.txt (one row per m).
    """
    path = RESULTS_DIR / f"{dataset}_m"
    m_values = M_VALUES
    m_files = [path / f"{method}_{int(round(m * 10))}.txt" for m in m_values]

    if all(os.path.exists(file) for file in m_files):
        df = pd.DataFrame([pd.read_csv(file, sep="\t").mean() for file in m_files])
    else:
        df = pd.read_csv(path / f"{method}.txt", sep="\t")

    df["m"] = m_values
    return df


def plot_analysis_J3(dataset, method='IMFCM'):
    """
    Plots the objective function J as a function of m and, on a second axis, its
    third derivative d3J/dm3, marking the value of m one step before the peak of the
    second derivative d2J/dm2 (when that peak is at least two steps from the start).

    Parameters:
        dataset (int or str): dataset identifier, used to find results/<dataset>_m.
        method (str): algorithm whose results are plotted.
    """

    # Load data
    path = RESULTS_DIR / f"{dataset}_m"
    df = load_m_results(dataset, method)

    # Sort by m
    df_sorted = df.sort_values("m")

    # First, second and third derivatives of J
    df_sorted["dJ/dm"] = np.gradient(df_sorted["J"].values, df_sorted["m"].values)
    df_sorted["d2J/dm2"] = np.gradient(df_sorted["dJ/dm"].values, df_sorted["m"].values)
    df_sorted["d3J/dm3"] = np.gradient(df_sorted["d2J/dm2"].values, df_sorted["m"].values)

    # Peak (maximum) of the second derivative
    peak_derivative_index = df_sorted["d2J/dm2"].idxmax()
    peak_pos = df_sorted.index.get_loc(peak_derivative_index)

    # Value of m one step before that peak
    if peak_pos >= 2:
        before_peak_index = df_sorted.index[peak_pos - 1]
        highlight_m = df_sorted.loc[before_peak_index, "m"]
        # highlight_d2 = df_sorted.loc[before_peak_index, "d2J/dm2"]
        highlight_d3 = df_sorted.loc[before_peak_index, "d3J/dm3"]
        m_text = f"$m = {highlight_m}$"
    else:
        highlight_m, highlight_d3, m_text = None, None, "No point available"

    # Plot
    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Plot J
    ax1.plot(df_sorted["m"], df_sorted["J"], marker='o', color='blue', label='Objective function $J$')
    ax1.set_xlabel("Fuzzifier value $m$", fontsize=14)
    ax1.set_ylabel("Objective function $J$", color='blue', fontsize=14)
    ax1.tick_params(axis='y', labelcolor='blue', labelsize=12)
    ax1.tick_params(axis='x', labelsize=12)
    ax1.grid(True, linestyle='--', linewidth=0.5)

    # Plot the third derivative on a secondary axis
    ax2 = ax1.twinx()
    ax2.plot(df_sorted["m"], df_sorted["d3J/dm3"], marker='s', color='purple', linestyle='-.', label='Third derivative $d^3J/dm^3$')
    ax2.set_ylabel("Third derivative $d^3J/dm^3$", color='purple', fontsize=14)
    ax2.tick_params(axis='y', labelcolor='purple', labelsize=12)

    # Highlight the point before the peak of the second derivative
    if highlight_m is not None:
        ax2.axvline(highlight_m, color='green', linestyle=':', label=f'Highlight at $m = {highlight_m}$')
        ax2.scatter(highlight_m, highlight_d3, color='green', s=120, zorder=5)
        ax2.text(highlight_m + 0.1, highlight_d3, m_text, fontsize=14, color='green', va='bottom')

    # plt.title(f"Dataset {dataset} - $J$ and its derivatives", fontsize=16)
    fig.tight_layout()

    # Save the figure (no plt.show(): a window would stop the script until it is closed)
    save_path = os.path.join(path, f"{method}_m_{dataset}.png")
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Figure saved to {save_path}")




def plot_analysis_J_all(dataset, method='IMFCM'):
    """Plots J(m) with its first, second and third derivatives and marks the m with the best ARI, NMI and FR."""

    # Load data
    path = RESULTS_DIR / f"{dataset}_m"
    df = load_m_results(dataset, method)

    # Sort and compute the derivatives
    df_sorted = df.sort_values("m")
    df_sorted["dJ/dm"] = np.gradient(df_sorted["J"].values, df_sorted["m"].values)
    df_sorted["d2J/dm2"] = np.gradient(df_sorted["dJ/dm"].values, df_sorted["m"].values)
    df_sorted["d3J/dm3"] = np.gradient(df_sorted["d2J/dm2"].values, df_sorted["m"].values)

    # Values of m where each metric is highest
    max_ari_m = df_sorted.loc[df_sorted["ARI"].idxmax(), "m"]
    max_nmi_m = df_sorted.loc[df_sorted["NMI"].idxmax(), "m"]
    max_fr_m = df_sorted.loc[df_sorted["FR"].idxmax(), "m"]

    # Plot
    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Curve of J
    line_j, = ax1.plot(df_sorted["m"], df_sorted["J"], marker='o', linestyle='-', color='blue', label='Objective function $J$')
    ax1.set_xlabel("Fuzzifier value $m$", fontsize=14)
    ax1.set_ylabel("Objective function $J$", color='blue', fontsize=14)
    ax1.tick_params(axis='y', labelcolor='blue', labelsize=12)
    ax1.tick_params(axis='x', labelsize=12)
    ax1.grid(True, linestyle='--', linewidth=0.5)

    # Secondary axis for the derivatives
    ax2 = ax1.twinx()
    line_d1, = ax2.plot(df_sorted["m"], df_sorted["dJ/dm"], marker='x', linestyle='--', color='red', label='First derivative $dJ/dm$')
    line_d2, = ax2.plot(df_sorted["m"], df_sorted["d2J/dm2"], marker='s', linestyle='-.', color='purple', label='Second derivative $d^2J/dm^2$')
    line_d3, = ax2.plot(df_sorted["m"], df_sorted["d3J/dm3"], marker='^', linestyle='-', color='brown', label='Third derivative $d^3J/dm^3$')
    ax2.set_ylabel("Derivatives of $J$", color='black', fontsize=14)
    ax2.tick_params(axis='y', labelcolor='black', labelsize=12)

    # Vertical lines at the maxima of the metrics
    line_ari = ax1.axvline(max_ari_m, color='green', linestyle=':', label=f'Max ARI at $m={max_ari_m}$')
    line_nmi = ax1.axvline(max_nmi_m, color='orange', linestyle=':', label=f'Max NMI at $m={max_nmi_m}$')
    line_fr = ax1.axvline(max_fr_m, color='deepskyblue', linestyle=':', label=f'Max FR at $m={max_fr_m}$')

    # Combined legend
    lines = [line_j, line_d1, line_d2, line_d3, line_ari, line_nmi, line_fr]
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc='upper right', fontsize=11)

    fig.tight_layout()

    # Save the figure (no plt.show(): a window would stop the script until it is closed)
    save_path = os.path.join(path, f"{method}_m_all_{dataset}.png")
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Figure saved to {save_path}")


def plot_metrics(dataset, method='IMFCM'):
    """
    Plots ARI, NMI, and FR for a given dataset as a function of the fuzzifier parameter m.

    Parameters:
        dataset (int or str): Identifier used to locate the dataset folder.
        method (str): Algorithm whose results are plotted.
    """

    # Load data
    df = load_m_results(dataset, method)

    # Create plot
    fig = plt.figure(figsize=(12, 6))
    plt.plot(df["m"], df["ARI"], marker='o', label="ARI", color='dodgerblue')
    plt.plot(df["m"], df["NMI"], marker='s', label="NMI", color='darkorange')
    plt.plot(df["m"], df["FR"], marker='^', label="FR", color='green', linestyle='--')

    plt.xlabel("Fuzzifier value $m$", fontsize=14)
    plt.ylabel("Metric value", fontsize=14)
    plt.grid(True, linestyle='--', linewidth=0.5)
    plt.legend(fontsize=12)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.tight_layout()

    # Save the figure (no plt.show(): a window would stop the script until it is closed)
    save_path = RESULTS_DIR / f"{dataset}_m" / f"{method}_metrics_{dataset}.png"
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Figure saved to {save_path}")



def consolidate_metric(results, metric):
    """One column per algorithm with the values of `metric`."""
    data = {}
    for algorithm, df in results.items():
        data[algorithm] = df[metric].values
    return pd.DataFrame(data)

def oriented(table, metric):
    """Table with higher = better (sign flipped for the metrics where lower is better)."""
    return -table if metric in LOWER_IS_BETTER else table


def plot_nemenyi_test(results, dataset=None):
    """Critical difference diagram (Friedman + Nemenyi, replications as blocks) for every metric.

    Saves results/<dataset>/nemenyi_<metric>.png (results/nemenyi_<metric>.png without a dataset).
    """
    out_dir = RESULTS_DIR / str(dataset) if dataset is not None else RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = set()
    for df in results.values():
        metrics.update(df.columns)

    for metric in sorted(metrics):
        table = oriented(consolidate_metric(results, metric), metric).dropna()
        ranks = st.mean_ranks(table).to_dict()
        cd = st.nemenyi_cd(table.shape[1], len(table))
        stat, p = st.friedman(table)
        save_path = out_dir / f"nemenyi_{metric}.png"
        st.plot_cd(ranks, cd, save_path, f"{metric}: Friedman chi2 = {stat:.1f}, p = {p:.2g}")
        print(f"Figure saved to {save_path}")


def pairwise_report(results, proposed, dataset=None, rope=st.ROPE):
    """Each method of `proposed` against every other method, per metric, with the replications
    as blocks: mean difference, Wilcoxon signed-rank (Holm), wins/ties/losses with the sign test
    (Holm) and the Bayesian signed-rank test (ROPE `rope`). For the metrics where lower is
    better the comparison uses the negated values, so 'wins' and P_proposed always mean the
    proposed method is better. Saves results/<dataset>/pairwise_tests.txt (tab-separated)
    when a dataset is given, and returns the table."""
    metrics = sorted(set.intersection(*[set(df.columns) for df in results.values()]))
    frames = []
    for metric in metrics:
        table = oriented(consolidate_metric(results, metric), metric).dropna()
        out = st.pairwise_comparisons(table, [p for p in proposed if p in table], list(table.columns), rope)
        out.insert(0, "metric", metric)
        frames.append(out)
    report = pd.concat(frames, ignore_index=True)
    report["p_wilcoxon_holm"] = st.holm(report["p_wilcoxon"])
    report["p_sign_holm"] = st.holm(report["p_sign"])
    if dataset is not None:
        path = RESULTS_DIR / str(dataset) / "pairwise_tests.txt"
        report.to_csv(path, sep="\t", index=False, float_format="%.6g")
        print(f"Table saved to {path}")
    return report

def print_latex_tables_statistics(statistics, methods, dataset, results):
    """Print one LaTeX table per metric with the mean and standard deviation of every method.

    The best mean is in bold, with * when the Wilcoxon test of the best method
    against every other one gives p < 0.05.
    """
    # Format the mean and the standard deviation
    def format_mean(mean):
        return f"{mean:.4f}"

    def format_std(std):
        return f"({std:.4f})"

    # Check that every method is in the data
    for method in methods:
        if method not in statistics:
            raise ValueError(f"Method {method} was not found in the input data.")

    # Available metrics (e.g. ARI, FR, ...)
    # All metrics are assumed to be present for the first method
    metrics = statistics[methods[0]].index.tolist()

    # One table per metric
    for metric in metrics:
        best_method = max(methods, key=lambda method: statistics[method].loc[metric, 'Mean'])
        p_values = wilcoxon_test(results, method=best_method)[metric]
        #print(p_values)
        significant = all(p < 0.05 for p in p_values.values())
        print(f"% Table for {metric}")
        print("\\begin{adjustbox}{width=\\textwidth}")
        print("\\begin{tabular}{|l|" + "c|" * len(methods) + "}")
        print("\\hline")
        print("Dataset & " + " & ".join(methods) + " \\\\")
        print("\\hline")
        # Row of means
        print(f"\\multirow{{2}}{{*}}{{{dataset}}} & " + " & ".join([("\\textbf{" + format_mean(statistics[method].loc[metric, 'Mean']) + "}" + ("*" if significant else "")) if method == best_method else format_mean(statistics[method].loc[metric, 'Mean']) for method in methods]) + " \\\\")
        # Row of standard deviations
        print(" & " + " & ".join([format_std(statistics[method].loc[metric, 'Standard deviation']) for method in methods]) + " \\\\")
        print("\\hline")
        print("\\end{tabular}")
        print("\\end{adjustbox}")
        print("\n")  # space between tables

def print_latex_tables_derivatives(dataset):
    """Print LaTeX rows with ARI, NMI and FR of IMFCM at m = 2.0, m = 1.7 and at the first peak of each derivative of J."""
    # Load data
    path = RESULTS_DIR / f"{dataset}_m" / "IMFCM.txt"
    df = pd.read_csv(path, sep="\t")

    # Define m values
    m_values = M_VALUES
    df["m"] = m_values

    df_sorted = df.sort_values("m").copy()
    df_sorted["dJ/dm"] = np.gradient(df_sorted["J"], df_sorted["m"])
    df_sorted["d2J/dm2"] = np.gradient(df_sorted["dJ/dm"], df_sorted["m"])
    df_sorted["d3J/dm3"] = np.gradient(df_sorted["d2J/dm2"], df_sorted["m"])

    def extract_peak_index(values):
        for i in range(1, len(values) - 1):
            if values[i] > values[i - 1] and values[i] > values[i + 1]:
                return i
        return None

    # Peaks of the derivatives
    peak_dj = df_sorted.iloc[extract_peak_index(df_sorted["dJ/dm"].values)]["m"]
    peak_d2j = df_sorted.iloc[extract_peak_index(df_sorted["d2J/dm2"].values)]["m"]
    peak_d3j = df_sorted.iloc[extract_peak_index(df_sorted["d3J/dm3"].values)]["m"]

    # Common headers
    m_targets = {
        "m = 2.0": 2.0,
        "m = 1.7": 1.7,
        "\\shortstack{1st peak $dJ/dm$}": peak_dj,
        "\\shortstack{1st peak $d^2J/dm^2$}": peak_d2j,
        "\\shortstack{1st peak $d^3J/dm^3$}": peak_d3j,
    }

    def format_val(val): return f"{val:.4f}"

    for metric in ["ARI", "NMI", "FR"]:
        # print(f"% Table for {metric}")
        # print("\\begin{adjustbox}{width=\\textwidth}")
        # print("\\begin{tabular}{|l|" + "c|" * len(m_targets) + "}")
        # print("\\hline")
        # print("Dataset & " + " & ".join(m_targets.keys()) + " \\\\")
        # print("\\hline")

        values_line = f"\\multirow{{2}}{{*}}{{{dataset}}} & "
        stds_line = " & "

        for label, m_val in m_targets.items():
            if m_val in df_sorted["m"].values:
                row = df_sorted[df_sorted["m"] == m_val]
                values_line += f"{format_val(row[metric].values[0])} & "
                stds_line += f"(0.0000) & "
            else:
                values_line += "- & "
                stds_line += "- & "

        print(values_line.rstrip("& ") + " \\\\")
        print(stds_line.rstrip("& ") + " \\\\")
        print("\\hline")
        # print("\\end{tabular}")
        # print("\\end{adjustbox}")
        # print("\n")






# Example of use (methods and dataset of results/39):
#   dataset = '39'
#   methods = ['FCM_D', 'FCM_PFCV', 'GK', 'FCM', 'MFCM', 'FCM_WD', 'FCM_Mahalanobis', 'FCM_CM', 'FCM_SM', 'FCM_MahalanobisFisher']
#   # methods = ['GK', 'FCM', 'FCM_D', 'FCM_S', 'MFCM', 'FCM_MFCM', 'FCM_WD', 'IMFCM']
#   desired_metrics = ("ARI", "NMI", "FR", "FARI", "FJaccard", "FSilhouette")
#   results = collect_txt(dataset, methods, desired_metrics)
#   statistics = collect_statistics(results)
#   p_values = wilcoxon_test(results, method='FCM_MahalanobisFisher')
#   # p_values_pso = wilcoxon_test(results, method='IMFCM_PSO2')
#   plot_analysis_J_all(dataset)
#   plot_metrics(dataset)
#   plot_nemenyi_test(results, dataset)
#   pairwise_report(results, ['RMFCM', 'Auto_RMFCM'], dataset)
#   print_latex_tables_statistics(statistics, methods, dataset, results)
#   print_latex_tables_derivatives(dataset)

# Figures of IMFCM2 as a function of m (results/{id}_m/IMFCM2_{m*10}.txt)
if __name__ == "__main__":
    for dataset in ['32', '37', '38', '36', '30', '31', '27', '29', '34', '35']:
        plot_metrics(dataset, method='IMFCM2')
        plot_analysis_J3(dataset, method='IMFCM2')
        plot_analysis_J_all(dataset, method='IMFCM2')
